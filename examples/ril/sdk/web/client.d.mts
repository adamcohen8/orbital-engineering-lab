export interface Frame {
  v: "oel.ril.dock.v1";
  tick: string;
  time_ns: string;
  origin: "target";
  id: "chaser";
  m: [number,number,number];
  bn: [number,number,number,number];
  phase: "approach" | "contact" | "captured" | "mated" | "separated";
  events: string[];
  command: string;
  receipt: "" | "released_to_stack";
}
export function decode(line: string): Frame;
export function bodyX(bn: Frame["bn"]): Frame["m"];
export function observe(key: string, receive: (frame: Frame) => void,
  status?: (state: "connected" | "reconnecting" | "closed") => void, interval?: number): () => void;
