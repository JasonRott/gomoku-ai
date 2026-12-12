from dataclasses import replace

from experiments.exp_004_gomoku.core.policy import Decision
from experiments.exp_004_gomoku.demo.web.game import Game, Settings, calculate
from research_portal.access import Access
from research_portal.sessions import SessionStore

ORIGIN = "http://127.0.0.1:8080"
SECRET = "test-fixture-session-recovery-" * 2


def command(session, name, request_id, **kwargs):
    return session.game.command(name, session.game.view().version, request_id, **kwargs)


def owner_setup():
    access = Access(8080, SECRET)
    return access, access.login(SECRET, ORIGIN), access.login(SECRET, ORIGIN)


def test_owner_can_resume_from_new_browser_but_id_does_not_grant_access():
    access, first, second = owner_setup()
    other = replace(second, owner="another-owner")
    store = SessionStore(lambda grant: access.valid(grant) or grant is other)
    session = store.create(first, "EXP-004", Game)
    other_game = store.create(first, "EXP-004", Game)
    assert store.attach(session, first, "tab-A")
    assert command(session, "start", "start", settings=Settings())
    assert command(session, "move", "center", action=112)
    store.detach(session, "tab-A")
    assert store.find(other, "EXP-004", session.id) is None
    assert not store.attach(session, other, "forbidden")
    assert not store.list(other, "EXP-004")
    assert store.find(second, "EXP-002", session.id) is None
    assert store.find(second, "EXP-004", session.id) is session
    assert store.attach(session, second, "phone")
    assert other_game.game.trajectory() == ()
    assert session.game.trajectory() == (112,)
    assert not store.allowed(session, first, "phone")
    assert not store.end(session, first, "phone")


def test_last_tab_disconnect_pauses_and_discards_stale_worker_without_changing_rng():
    access, grant, phone = owner_setup()
    store = SessionStore(access.valid)
    session = store.create(grant, "EXP-004", Game)
    assert store.attach(session, grant, "desktop")
    assert store.attach(session, grant, "tab-2")
    assert command(session, "start", "start", settings=Settings("Random", "Tactical", 404))
    assert command(session, "auto", "auto")
    outstanding = session.game.claim()
    expected = calculate(outstanding)
    store.detach(session, "desktop")
    assert session.game.view().auto
    assert not outstanding.cancelled.is_set()
    store.detach(session, "tab-2")
    assert outstanding.cancelled.is_set()
    assert store.attach(session, phone, "phone")
    assert not session.game.view().auto and session.game.view().ply == 0
    assert not session.game.finish(outstanding, expected)
    assert command(session, "step", "next")
    replacement = session.game.claim()
    assert calculate(replacement) == expected
    assert session.game.finish(replacement, expected)
    assert session.game.trajectory() == (expected.action,)


def test_multi_tab_version_race_revocation_idle_expiry_and_end():
    access, first, second = owner_setup()
    clock = [1.0]
    store = SessionStore(access.valid, clock=lambda: clock[0], idle_age=5)
    session = store.create(first, "EXP-004", Game)
    assert store.attach(session, first, "one") and store.attach(session, second, "two")
    assert command(session, "start", "start", settings=Settings("Human", "Human"))
    version = session.game.view().version
    assert session.game.command("move", version, "one-move", action=112)
    assert not session.game.command("move", version, "two-move", action=113)
    assert not command(session, "move", "one-move", action=114)
    access.revoke(first)
    assert not store.allowed(session, first, "one")
    assert store.allowed(session, second, "two") and store.live(session)
    store.detach(session, "two")
    clock[0] += 6
    assert store.find(second, "EXP-004", session.id) is None
    new = store.create(second, "EXP-004", Game)
    assert store.attach(new, second, "two")
    assert command(new, "start", "new-start", settings=Settings("Random", "Tactical"))
    assert command(new, "step", "new-step")
    pending = new.game.claim()
    assert store.end(new, second, "two")
    assert not new.connections and not store.live(new)
    assert pending.cancelled.is_set()
    assert not new.game.finish(pending, Decision(112))
