import {bodyX, decode, observe, type Frame} from "./client.mjs";

export function position(line: string): Frame["m"] {
  return decode(line).m;
}

export function attach(key: string, target: HTMLElement) {
  return observe(key, frame => {
    target.textContent = frame.tick + " · body X " + bodyX(frame.bn).join(", ");
  });
}
