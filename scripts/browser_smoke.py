"""Optional Chromium smoke test of the installed loopback demo."""

from argparse import ArgumentParser
from collections import deque
import itertools
import json
import os
from pathlib import Path
from secrets import token_urlsafe
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from threading import Thread
from urllib.request import urlopen

from websocket import create_connection


def wait_for(callback, name):
    deadline = monotonic() + 25
    while monotonic() < deadline:
        result = callback()
        if result:
            return result
        sleep(.15)
    raise AssertionError(name)


class Browser:
    def __init__(self, socket):
        self.socket = socket
        self.ids = itertools.count(1)
        self.errors = []
        self.call("Runtime.enable")

    def call(self, method, **params):
        ident = next(self.ids)
        self.socket.send(json.dumps(dict(id=ident, method=method, params=params)))
        while True:
            reply = json.loads(self.socket.recv())
            if reply.get("method") == "Runtime.exceptionThrown":
                self.errors.append(reply["params"]["exceptionDetails"]["text"])
            if reply.get("id") == ident:
                if "error" in reply:
                    raise RuntimeError(reply["error"])
                return reply["result"]

    def js(self, expression):
        result = self.call("Runtime.evaluate", expression=expression, returnByValue=True)
        if "exceptionDetails" in result:
            details = result["exceptionDetails"]
            raise RuntimeError(details.get("exception", {}).get("description", details["text"]))
        return result["result"].get("value")

    def wait(self, expression):
        return wait_for(lambda: self.js(expression), expression)

    def navigate(self, url):
        self.call("Page.navigate", url=url)

    def click(self, selector):
        element = f'document.querySelector({json.dumps(selector)})'
        self.wait(f'{element}?.isConnected && !{element}.disabled')
        self.js(f'{element}.click()')

    def button(self, title):
        query = f'[...document.querySelectorAll("button")].find(e=>e.textContent.trim()==={json.dumps(title)} && e.offsetParent)'
        self.wait(query + "?.isConnected")
        self.js(query + ".click()")

    def expansion(self, title):
        query = f'[...document.querySelectorAll(".q-expansion-item__container > .q-item")].find(e=>e.textContent.includes({json.dumps(title)}))'
        self.wait(query + "?.isConnected")
        self.js(query + ".click()")

    def board(self, ply):
        self.wait(f'document.querySelector(".gomoku-grid")?.dataset.ply === "{ply}"')


def exercise(edge, origin, secret):
    with TemporaryDirectory(ignore_cleanup_errors=True) as directory:
        process = subprocess.Popen([str(edge),"--headless=new","--disable-gpu","--no-first-run",
                                    "--remote-debugging-port=0",f"--user-data-dir={directory}","about:blank"],
                                   stdout=subprocess.DEVNULL,
                                   stderr=subprocess.DEVNULL)
        try:
            port_file = Path(directory)/"DevToolsActivePort"
            lines = wait_for(lambda: port_file.read_text().splitlines() if port_file.is_file() else [],
                             "Edge DevTools didn't start")
            endpoint = f"http://127.0.0.1:{lines[0]}/json/list"
            with urlopen(endpoint, timeout=5) as reply:
                target = next(row for row in json.load(reply) if row["type"] == "page")
            socket = create_connection(target["webSocketDebuggerUrl"], suppress_origin=True, timeout=25)
            try:
                run(Browser(socket),origin,secret)
            finally:
                socket.close()
        finally:
            process.terminate()
            process.wait(timeout=10)


def run(browser, origin, secret):
    browser.navigate(origin)
    browser.wait('document.querySelector("input[name=secret]")?.isConnected')
    browser.js(f'document.querySelector("input[name=secret]").value={json.dumps(secret)};document.querySelector("form").submit()')
    browser.click("[data-session-new]")
    browser.board(0)
    browser.click('[data-command="start"]')
    browser.wait('!document.querySelector(".gomoku-setup")?.getBoundingClientRect().height')
    browser.click('[data-action="112"]')
    browser.board(1)
    browser.click('[data-command="step"]')
    browser.board(2)
    browser.wait('!!document.querySelector(".gomoku-grid .last.white")')
    browser.expansion("初始局面")
    browser.button("Replay")
    browser.wait('!!document.querySelector(".replay-board .gomoku-grid")')
    browser.click("[data-session-end]")
    browser.click("[data-session-end-confirm]")
    browser.wait('!!document.querySelector("[data-session-new]")')
    browser.navigate(origin + "/experiments/gomoku/research")
    browser.wait('document.body.textContent.includes("S2") && document.body.textContent.includes("Standard")')
    print("Browser: login, game creation, Human H8, CPU reply, Replay, session cleanup and dashboard pass.")


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--browser", type=Path, required=True, help="Chromium or Edge executable")
    cli.add_argument("--port", type=int, default=8124)
    cli.add_argument("--models", type=Path, help="Use verified weights. Default tests the model-free demo.")
    args = cli.parse_args()
    secret = token_urlsafe(32)
    origin = f"http://127.0.0.1:{args.port}"
    with TemporaryDirectory() as folder:
        model_path = args.models.resolve() if args.models else Path(folder) / "missing-models"
        environment = {**os.environ, "GOMOKU_AI_ACCESS_KEY":secret}
        environment.pop("PYTHONPATH", None)
        process = subprocess.Popen(
            [sys.executable, "-m", "gomoku_ai", "--port", str(args.port), "--models", str(model_path)],
            cwd=folder, env=environment, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace",
        )
        messages = deque(maxlen=20)
        reader = Thread(target=messages.extend, args=(process.stdout,), daemon=True)
        reader.start()
        try:
            def online():
                if process.poll() is not None:
                    reader.join(timeout=1)
                    raise RuntimeError("Demo exited: " + "".join(messages))
                try:
                    with urlopen(origin+"/login", timeout=2) as response:
                        return response.status == 200
                except OSError:
                    return False
            wait_for(online, "The installed demo did not start")
            exercise(args.browser, origin, secret)
        finally:
            process.terminate()
            process.wait(timeout=10)
            reader.join(timeout=2)
            process.stdout.close()



if __name__ == "__main__":
    main()
