// Portable decoder. Wire IDs stay strings, including on 32-bit hosts.
const version = "oel.ril.dock.v1";
const uint = s => typeof s === "string" && /^(0|[1-9][0-9]{0,19})$/.test(s) && BigInt(s) <= 18446744073709551615n;
const vector = (a,n) => Array.isArray(a) && a.length === n && a.every(Number.isFinite);

export function decode(line) {
  if (typeof line !== "string" || line.length > 2049) throw Error("frame length");
  const f = JSON.parse(line);
  if (f?.v !== version || f.id !== "chaser" || f.origin !== "target" ||
      Object.keys(f).length !== 11 || !uint(f.tick) || !uint(f.time_ns) ||
      !vector(f.m,3) || !vector(f.bn,4) || Math.abs(Math.hypot(...f.bn)-1) > 1e-8 ||
      !/^(approach|contact|captured|mated|separated)$/.test(f.phase) ||
      !Array.isArray(f.events) || f.events.length > 64 ||
      !f.events.every(s => typeof s === "string" && /^\d+\/[a-z_]+$/.test(s) && uint(s.split("/")[0])) ||
      !(f.command === "" && f.receipt === "" || f.command === f.tick && f.receipt === "released_to_stack"))
    throw Error("invalid docking frame");
  return f;
}

export function bodyX([w,x,y,z]) {
  return [1-2*(y*y+z*z), 2*(x*y+w*z), 2*(x*z-w*y)];
}

// A new request is made only after the last one settles. No pilot or event replay.
export function observe(key, receive, status = () => {}, interval = 50) {
  if (!/^[0-9a-f]{64}$/.test(key)) throw Error("invalid invitation");
  let stopped = false, timer, active, last = -1n, retry = 100;
  async function sample() {
    active = new AbortController();
    const timeout = setTimeout(() => active.abort(), 1500);
    let wait = interval;
    try {
      const response = await fetch("/sample", {method:"POST", redirect:"error", cache:"no-store",
        credentials:"omit", headers:{Authorization:"Bearer "+key}, signal:active.signal});
      if (response.status === 403 || response.status === 410) {
        stopped = true;
        status("closed");
        return;
      }
      if (!response.ok) throw Error("offline");
      const frame = decode(await response.text());
      if (frame.command || BigInt(frame.tick) < last) throw Error("unexpected projection");
      if (stopped) return;
      if (BigInt(frame.tick) > last) receive(frame);
      last = BigInt(frame.tick);
      retry = 100;
      status("connected");
    } catch {
      if (!stopped) status("reconnecting");
      wait = retry;
      retry = Math.min(2000, retry * 2);
    } finally {
      clearTimeout(timeout);
      if (!stopped) timer = setTimeout(sample, wait);
    }
  }
  sample();
  return () => { stopped = true; clearTimeout(timer); active.abort(); };
}
