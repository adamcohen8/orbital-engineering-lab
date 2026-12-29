import assert from "node:assert/strict";
import test from "node:test";

test("Duel returns to the lobby when session storage is blocked", (t) => exerciseLobby(t, true));
test("Duel clears its stored reconnect data on lobby return", (t) => exerciseLobby(t, false));

async function exerciseLobby(t, blocked) {
  const elements = new Map();
  function element(id) {
    if (!elements.has(id)) {
      const classes = new Set();
      const listeners = new Map();
      elements.set(id, {
        dataset: {},
        classList: {
          add: (value) => classes.add(value),
          remove: (value) => classes.delete(value),
          contains: (value) => classes.has(value),
          toggle: (value, active) => active ? classes.add(value) : classes.delete(value),
        },
        addEventListener: (name, callback) => listeners.set(name, callback),
        activate: (name) => listeners.get(name)({ preventDefault() {} }),
        setAttribute() {},
      });
    }
    return elements.get(id);
  }

  const location = new URL("http://localhost:8787/?room=ABC123");
  const sockets = [];
  const replaceState = (_state, _title, url) => { location.href = url; };
  const window = { location, addEventListener() {} };
  const saved = new Map();
  const storage = {
    getItem: (key) => saved.get(key) ?? null,
    setItem: (key, value) => saved.set(key, value),
    removeItem: (key) => saved.delete(key),
  };
  Object.defineProperty(window, "sessionStorage", {
    get() {
      if (blocked) throw new DOMException("Storage disabled", "SecurityError");
      return storage;
    },
  });
  const globals = {
    window,
    location,
    history: { replaceState },
    document: {
      body: element("body"),
      getElementById: element,
      querySelector: () => null,
      querySelectorAll: () => [],
      addEventListener() {},
    },
    Audio: class extends EventTarget {},
    WebSocket: class extends EventTarget {
      static OPEN = 1;

      constructor(url) {
        super();
        this.url = url;
        this.readyState = 0;
        sockets.push(this);
      }
      close(code) { this.closeCode = code; }
    },
    requestAnimationFrame() {},
  };
  for (const [name, value] of Object.entries(globals)) {
    const previous = Object.getOwnPropertyDescriptor(globalThis, name);
    Object.defineProperty(globalThis, name, { value, configurable: true });
    t.after(() => {
      if (previous) Object.defineProperty(globalThis, name, previous);
      else delete globalThis[name];
    });
  }
  t.mock.method(globalThis, "fetch", async (url) => {
    assert.equal(url, "/api/rooms/ABC123/join");
    return Response.json({ room_code: "ABC123", reconnect_token: "test-token", player: { id: "player" } });
  });

  await import(`../public/src/client/app.js?blocked=${blocked}`);
  assert.equal(element("join-code").value, "ABC123");
  await element("join-form").activate("submit");
  assert.equal(sockets.length, 1);
  assert.equal(new URL(sockets[0].url).searchParams.get("room"), "ABC123");
  assert.equal(element("body").classList.contains("duel-active"), true);

  if (!blocked) {
    assert.equal(JSON.parse(saved.get("rpo-duel-session")).roomCode, "ABC123");
  }
  element("return-lobby").activate("click");
  assert.equal(saved.has("rpo-duel-session"), false);
  assert.equal(sockets[0].closeCode, 1000);
  assert.equal(element("body").classList.contains("duel-active"), false);
  assert.equal(element("landing-view").classList.contains("hidden"), false);
  assert.equal(location.searchParams.has("room"), false);
}
