import { OrthographicCamera, Vector3 } from "three";
import { field, domains, colors, steps } from "./math.ts";
type Point = number[];
function context(el: HTMLCanvasElement) {
  const w = el.clientWidth,
    h = el.clientHeight,
    d = Math.min(devicePixelRatio, 2);
  if (el.width !== Math.round(w * d) || el.height !== Math.round(h * d)) {
    el.width = Math.round(w * d);
    el.height = Math.round(h * d);
  }
  const c = el.getContext("2d")!;
  c.setTransform(d, 0, 0, d, 0, 0);
  c.clearRect(0, 0, w, h);
  return { w, h, c };
}
function line(
  c: CanvasRenderingContext2D,
  p: Point[],
  color: string,
  width = 1,
) {
  c.strokeStyle = color;
  c.lineWidth = width;
  c.beginPath();
  for (const [x, y] of p) c.lineTo(x, y);
  c.stroke();
}
function dot(
  c: CanvasRenderingContext2D,
  [x, y]: Point,
  color: string,
  r: number,
) {
  c.beginPath();
  c.arc(x, y, r, 0, Math.PI * 2);
  c.fillStyle = color;
  c.fill();
  c.strokeStyle = "#081623";
  c.lineWidth = 1.4;
  c.stroke();
}
const ramp = [
  [21, 22, 77],
  [54, 51, 157],
  [46, 101, 212],
  [15, 167, 198],
  [62, 226, 197],
  [179, 255, 201],
];
function shade(t: number) {
  const n = Math.min(4.999, 5 * t),
    k = Math.floor(n);
  return (
    "rgb(" +
    ramp[k]
      .map((a, j) => Math.round(a + (ramp[k + 1][j] - a) * (n - k)))
      .join(",") +
    ")"
  );
}
// Project with Three.js, caching the static surface for low-power devices without WebGL.
export class View {
  angle = 0.51;
  tilt = 0.54;
  zoom = 1;
  flat = false;
  cache = document.createElement("canvas");
  key = "";
  draw(
    el: HTMLCanvasElement,
    s: number,
    paths: Point[][],
    tick: number,
    on: boolean[],
  ) {
    const { w, h, c } = context(el);
    if (!w || !h) return;
    const [a, b, d, e] = domains[s],
      flat = this.flat,
      angle = this.angle;
    const camera = new OrthographicCamera(-1, 1, 1, -1, 0.01, 100);
    camera.position
      .set(
        Math.sin(angle) * Math.cos(this.tilt),
        Math.sin(this.tilt),
        Math.cos(angle) * Math.cos(this.tilt),
      )
      .multiplyScalar(5);
    camera.lookAt(0, 0, 0);
    camera.updateMatrixWorld();
    const scale = Math.min(w * 0.319, h * 0.41) * this.zoom;
    const max = [310, 650, 145, 205][s];
    function project(x: number, y: number, f: number) {
      const u = ((x - a) / (b - a)) * 2 - 1,
        v = ((y - d) / (e - d)) * 2 - 1;
      const z =
        f < 0
          ? -0.08
          : Math.min(1, Math.log1p((1.8 * f) / max) / Math.log(2.8));
      const p = new Vector3(u, (z - 0.48) * 0.78, -v);
      if (flat) p.set(u, v, 0);
      else p.project(camera);
      return [w / 2 + p.x * scale, h * 0.52 - p.y * scale, z, p.z];
    }
    const key = [s, w, h, angle, this.tilt, this.zoom, flat, el.width].join(
      ",",
    );
    if (key !== this.key) {
      this.key = key;
      const layer = this.cache;
      layer.width = el.width;
      layer.height = el.height;
      const g = layer.getContext("2d")!;
      g.setTransform(c.getTransform());
      g.font = "11px monospace";
      g.fillStyle = "#8495b3";
      g.textAlign = "center";
      for (let i = -3; i <= 13; i++) {
        const u = a + ((b - a) * i) / 10,
          v = d + ((e - d) * i) / 10;
        line(
          g,
          [
            project(u, d - 0.3 * (e - d), -1),
            project(u, e + 0.3 * (e - d), -1),
          ],
          "#334b693d",
        );
        line(
          g,
          [
            project(a - 0.3 * (b - a), v, -1),
            project(b + 0.3 * (b - a), v, -1),
          ],
          "#334b693d",
        );
      }
      const n = 74;
      const mesh = Array.from({ length: n + 1 }, (_, i) =>
        Array.from({ length: n + 1 }, (_, j) => {
          const x = a + ((b - a) * i) / n,
            y = d + ((e - d) * j) / n;
          return project(x, y, field(s, x, y)[0]);
        }),
      );
      const faces = [];
      for (let i = 0; i < n; i++)
        for (let j = 0; j < n; j++) {
          const p = [
            mesh[i][j],
            mesh[i + 1][j],
            mesh[i + 1][j + 1],
            mesh[i][j + 1],
          ];
          faces.push({ p, depth: p[0][3] + p[2][3] });
        }
      faces.sort((a, b) => b.depth - a.depth);
      for (const { p } of faces) {
        const f = (p[0][2] + p[2][2]) / 2;
        g.fillStyle = shade(f);
        g.beginPath();
        for (const [x, y] of p) g.lineTo(x, y);
        g.closePath();
        g.strokeStyle = g.fillStyle;
        g.lineWidth = 1;
        g.stroke();
        g.fill();
        g.lineWidth = 0.65;
        g.strokeStyle = "rgba(5,19,62,.38)";
        g.stroke();
      }
      g.fillStyle = "#8da4c4";
      for (let i = 0; i <= 4; i++) {
        const x = a + ((b - a) * i) / 4,
          y = d + ((e - d) * i) / 4;
        const u = project(x, d - 0.06 * (e - d), -1),
          v = project(b + 0.065 * (b - a), y, -1);
        g.fillText(i === 2 ? "x = " + x : String(x), u[0], u[1] + 6);
        if (s !== 3 && i !== 0)
          g.fillText(i === 2 ? "y = " + y : String(y), v[0], v[1] + 6);
      }
    }
    c.drawImage(this.cache, 0, 0, w, h);
    c.lineJoin = "round";
    c.lineCap = "round";
    const ends: Point[][] = [];
    paths.forEach((path, i) => {
      if (!on[i]) return;
      const points = path
        .slice(0, tick + 1)
        .map(([x, y, f]) => project(x, y, f));
      ends[i] = points;
      line(c, points, "#070925b5", 4.6);
      line(c, points, colors[i], 2.45);
    });
    ends.forEach((p, i) => {
      if (p.length > tick) {
        c.shadowBlur = 12;
        c.shadowColor = colors[i];
        dot(c, p[tick], colors[i], 5.6);
        c.shadowBlur = 0;
      }
    });
    const [x, y, f] = paths[0][0];
    dot(c, project(x, y, f), "white", 4);
  }
}
export function chart(
  el: HTMLCanvasElement,
  paths: Point[][],
  tick: number,
  on: boolean[],
) {
  const { w, h, c } = context(el),
    right = w - 19,
    bottom = h - 21;
  const X = (i: number) => 46 + ((right - 46) * i) / steps,
    Y = (f: number) =>
      9 + ((bottom - 9) * (4 - Math.max(-12, Math.min(4, Math.log10(f))))) / 16;
  c.font = "10px monospace";
  c.fillStyle = "#899ab3";
  c.textAlign = "right";
  for (let i = -12; i <= 4; i += 4) {
    const y = Y(10 ** i);
    line(
      c,
      [
        [46, y],
        [right, y],
      ],
      "#243044",
    );
    c.fillText("1e" + i, 38, y + 3);
  }
  c.textAlign = "center";
  for (let i = 0; i <= steps; i += w < 480 ? 60 : 30) {
    line(
      c,
      [
        [X(i), 9],
        [X(i), bottom],
      ],
      "#202c3e",
    );
    c.fillText(String(i), X(i), h - 4);
  }
  line(
    c,
    [
      [X(tick), 8],
      [X(tick), bottom],
    ],
    "#93a6bf",
  );
  paths.forEach((path, i) => {
    if (!on[i]) return;
    const all = path.map((v, k) => [X(k), Y(v[2])]);
    line(c, all, colors[i] + "60", 1.45);
    const p = all.slice(0, tick + 1);
    line(c, p, colors[i], 1.8);
    dot(c, p.at(-1)!, colors[i], 3.6);
  });
}
