import "./style.css";
import threeLicense from "./node_modules/three/LICENSE?raw";
import license from "../LICENSE?raw";
import { names, colors, scenes, starts, rates, steps, run } from "./math.ts";
import { View, chart } from "./view.ts";
import { theory } from "./theory.ts";
const icons: Record<string, string> = {
  share:
    "M8 11l8-5M8 13l8 5 M8 12a3 3 0 1 1-6 0 3 3 0 1 1 6 0 M22 5a3 3 0 1 1-6 0 3 3 0 1 1 6 0M22 19a3 3 0 1 1-6 0 3 3 0 1 1 6 0",
  globe:
    "M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M2 12h20M12 2q-9 10 0 20q9-10 0-20",
  play: "M6 3v18l14-9Z",
  pause: "M8 4v16M16 4v16",
  reset: "M3 5v6h6M3 11a9 9 0 1 1 2 7",
  step: "M6 5v14l10-7ZM19 5v14",
  expand: "M3 9V3h6M15 3h6v6M21 15v6h-6M9 21H3v-6",
  mouse: "M5 9a7 7 0 0 1 14 0v6a7 7 0 0 1-14 0ZM12 6v4",
  github:
    "M9 22v-4c-4 1-4-2-6-2M15 22v-4q0-2-1-2c8-1 8-8 6-10q1-2 0-4l-5 2q-3-1-6 0L4 2Q3 4 4 6c-2 2-2 9 6 10q-1 0-1 2",
  close: "M5 5l14 14M19 5L5 19",
  arrow: "M4 12h16m-6-6 6 6-6 6",
};
const icon = (key: string) =>
  `<svg viewBox="0 0 24 24" fill="${key === "play" ? "currentColor" : "none"}" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="${icons[key]}"/></svg>`;
const logo =
  '<svg viewBox="0 0 40 40" fill="none" stroke-width="2.6" stroke-linejoin="round"><path stroke="#65ede1" d="M2 20 19 4l19 9-17 16Z"/><path stroke="#49bfff" d="m3 25 18 9 16-15"/><path stroke="#928aff" d="m5 31 16 7 14-12"/><path stroke="#65ede1" d="M10 22 20 12l11 5"/></svg>';
const $ = (id: string) => document.getElementById(id)!;
const input = (id: string) => $(id) as HTMLInputElement;
const click = (id: string, fn: () => void) => ($(id).onclick = fn);
const query = new URLSearchParams(location.hash.slice(1));
function num(key: string, def: number, min: number, max: number) {
  const n = Number(query.get(key));
  return query.get(key) && Number.isFinite(n) && n >= min && n <= max ? n : def;
}
let zh = query.get("lang") === "zh",
  s = Math.floor(num("s", 0, 0, 3)),
  lr = num("lr", rates[s], 0.00001, 0.25),
  beta = num("b", s === 3 ? 4 / 9 : 0.85, 0, 0.99),
  tick = Math.floor(num("t", 32, 0, steps)),
  speed = num("speed", 1, 0.25, 4);
let mask = Math.floor(num("m", 31, 1, 31)),
  on = names.map((_, i) => !!(mask & (1 << i)));
const view = new View();
view.flat = query.get("flat") === "1";
let paths: number[][][] = [],
  playing = false,
  timer = 0;
const t = (a: string, b: string) => (zh ? b : a);
const sceneNames = () => [
  "Himmelblau",
  "Rosenbrock",
  t("Quadratic", "二次函数"),
  t("LRP · Piecewise", "LRP 分段二次"),
];
function button(id: string, key: string, label: string, cls = "outline") {
  return `<button id="${id}" class="${cls}" aria-label="${label}" title="${label}">${icon(key)}</button>`;
}
function mount() {
  stop();
  document.documentElement.lang = zh ? "zh-CN" : "en";
  const speedOptions = [0.25, 0.5, 1, 2, 4];
  $("app").innerHTML =
    `<header><div><div class="brand">${logo}<div>Optima <span>Lab</span></div></div>
<nav><button class="active" id="arena">${t("Playground", "算法竞技场")}</button><button id="cases">${t("Failure cases", "失败实验")}</button><button id="theory">${t("Theory", "数学原理")}</button></nav>
<div class="tools"><button id="lang">${icon("globe")}${t("中文", "EN")}</button><a href="https://github.com/novopower/optima-theory" title="GitHub" target="_blank" rel="noopener">${icon("github")}</a><button class="primary" id="share">${icon("share")}${t("Share", "分享")}</button></div></div></header>
<main><div class="panel arena"><div class="stage"><canvas id="surface" aria-label="${t("Objective surface", "目标函数曲面")}"></canvas>
<div class="title"><select id="scene" aria-label="${t("Objective", "目标函数")}">${sceneNames()
      .map(
        (a, i) =>
          `<option value="${i}" ${s === i ? "selected" : ""}>${a}</option>`,
      )
      .join("")}</select>
<div class="row"><div class="segment"><button id="three">3D</button><button id="two">2D</button></div>${button("expand", "expand", t("Toggle full view", "切换全屏"))}</div></div>
<div class="overlay"><span class="mouse">${icon("mouse")}${t("Drag to rotate · Scroll to zoom", "拖动旋转 · 滚轮缩放")}</span><span id="position"></span>${button("home", "reset", t("Reset camera", "重置视角"))}</div></div>
<div class="controls"><button class="primary" id="play"></button>${button("step", "step", t("Next step", "单步前进"), "")}${button("reset", "reset", t("Rewind", "回到起点"), "")}
<input id="time" type="range" aria-label="${t("Iteration", "迭代次数")}" min="0" max="${steps}"><output id="counter"></output>
<select id="speed" aria-label="${t("Speed", "速度")}">${speedOptions.map((a) => `<option value="${a}" ${a === speed ? "selected" : ""}>${a}×</option>`).join("")}</select></div></div>
<aside class="panel"><section><div class="row"><h2>${t("Optimizers", "优化算法")}</h2><button class="link" id="all">${t("Select all", "全选")}</button></div>
<div class="row label"><span>${t("Algorithm", "算法")}</span><span>${t("Loss", "损失值")} f(x)</span></div>
${names.map((a, i) => `<label class="alg" style="--color:${colors[i]}"><input type="checkbox" id="a${i}" ${on[i] ? "checked" : ""}>${zh ? ["梯度下降", "Heavy Ball 重球法", "Nesterov 加速", "Adam", "AdaGrad"][i] : a}<output id="loss${i}"></output></label>`).join("")}</section>
<section><div class="row"><h2>${t("Parameters", "实验参数")}</h2><button id="defaults" class="link">${t("Reset", "恢复默认")}</button></div>
${["lr", "beta"].map((key, i) => `<label class="param"><span class="row">${i ? t("Momentum β", "动量 β") : t("Learning rate α", "学习率 α")}<output id="${key}Val"></output></span><input type="range" min="${i ? 0 : -5}" max="${i ? 0.99 : Math.log10(0.25)}" step="any" id="${key}"></label>`).join("")}
<p class="hint">${t("α is shared by all methods. β applies to Heavy Ball and Nesterov only.", "所有算法共用 α。β 仅用于重球法和 Nesterov。")}</p></section>
<section class="case"><h2>${t("The three-cycle trap", "三周期陷阱")}</h2><p class="hint">${t("Can momentum get stuck on a strongly convex function? Follow the last three steps.", "强凸函数上，动量法也会陷入循环吗？观察最后三步。")}</p><button id="cycle">${t("Explore the counterexample", "探索反例")}${icon("arrow")}</button></section></aside>
<div class="panel plot"><div class="row"><h2>${t("Convergence", "收敛曲线")}</h2><small>${t("Log loss vs. iteration · Faded lines preview later steps", "对数损失 · 淡线为后续迭代预览")}</small></div><canvas id="chart"></canvas></div>
<footer><button id="licenses" class="link">Optima Lab · MIT</button><span>Watch optimization algorithms think, compete, and fail.</span></footer></main>
<dialog id="dialog"></dialog><div hidden id="toast"></div>`;
  click("licenses", () =>
    modal(
      t("Licenses", "许可证"),
      '<pre style="white-space:pre-wrap">' +
        (license + "\\n" + threeLicense).replaceAll("<", "&lt;") +
        "</pre>",
    ),
  );
  click("lang", () => {
    zh = !zh;
    mount();
  });
  click("arena", () => window.scrollTo(0, 0));
  click("cases", cases);
  click("theory", () =>
    modal(t("Theory", "数学原理"), theory(zh, s, lr, beta)),
  );
  click("cycle", () => preset(2));
  click("share", share);
  click("play", () => (playing ? stop() : play()));
  click("step", () => {
    stop();
    tick = Math.min(steps, tick + 1);
    draw();
  });
  click("reset", () => {
    stop();
    tick = 0;
    draw();
  });
  input("time").oninput = () => {
    stop();
    tick = +input("time").value;
    draw();
  };
  $("speed").onchange = () => {
    speed = +input("speed").value;
    if (playing) play();
  };
  $("scene").onchange = () => {
    s = +input("scene").value;
    defaults();
  };
  click("defaults", defaults);
  click("all", () => {
    on.fill(true);
    names.forEach((_, i) => (input("a" + i).checked = true));
    draw();
  });
  names.forEach(
    (_, i) =>
      (input("a" + i).onchange = () => {
        on[i] = input("a" + i).checked;
        if (!on.some(Boolean)) {
          on[i] = input("a" + i).checked = true;
          toast(t("Keep one optimizer selected", "请至少选择一种算法"));
        }
        draw();
      }),
  );
  input("lr").oninput = () => {
    lr = +Math.pow(10, +input("lr").value).toPrecision(5);
    compute();
  };
  input("beta").oninput = () => {
    beta = +Number(input("beta").value).toFixed(3);
    compute();
  };
  click("three", () => {
    view.flat = false;
    draw();
  });
  click("two", () => {
    view.flat = true;
    draw();
  });
  click("home", () => {
    view.angle = 0.51;
    view.zoom = 1;
    view.tilt = 0.54;
    draw();
  });
  click("expand", () => {
    $("surface").closest(".arena")!.classList.toggle("big");
    draw();
  });
  $("chart").onclick = (e) => {
    stop();
    tick = Math.max(
      0,
      Math.min(
        steps,
        Math.round(((e.offsetX - 46) / ($("chart").clientWidth - 65)) * steps),
      ),
    );
    draw();
  };
  camera();
  stop();
  compute();
}
function defaults() {
  lr = rates[s];
  beta = s === 3 ? 4 / 9 : 0.85;
  tick = s === 3 ? 60 : 32;
  view.zoom = 1;
  mount();
}
function compute() {
  paths = names.map((_, i) => run(s, i, lr, beta));
  input("lr").value = String(Math.log10(lr));
  input("beta").value = String(beta);
  $("lrVal").textContent = lr === 1 / 9 ? "1/9" : String(lr);
  $("betaVal").textContent = beta === 4 / 9 ? "4/9" : String(beta);
  draw();
}
function draw() {
  view.draw($("surface") as HTMLCanvasElement, s, paths, tick, on);
  chart($("chart") as HTMLCanvasElement, paths, tick, on);
  $("two").classList.toggle("active", view.flat);
  $("three").classList.toggle("active", !view.flat);
  $("counter").textContent = tick + " / " + steps;
  input("time").value = String(tick);
  for (const id of ["lr", "beta", "time"]) {
    const el = input(id);
    el.style.setProperty(
      "--fill",
      (100 * (+el.value - Number(el.min))) / (+el.max - Number(el.min)) + "%",
    );
  }
  paths.forEach((p, i) => {
    const f = p[tick]?.[2];
    $("loss" + i).textContent = !on[i]
      ? "—"
      : f == null
        ? t("Diverged", "发散")
        : f === 0
          ? "0"
          : f < 0.001 || f >= 10000
            ? f.toExponential(2)
            : f.toFixed(4);
  });
  $("position").textContent =
    s === 3 && on[1] && paths[1][tick]
      ? "HB x: " +
        paths[1]
          .slice(Math.max(0, tick - 2), tick + 1)
          .map((a) => a[0].toFixed(4))
          .join(" → ")
      : "x₀ = (" + (s === 3 ? "3.3" : starts[s].join(", ")) + ")";
}
function stop() {
  playing = false;
  clearInterval(timer);
  if ($("play")) $("play").innerHTML = icon("play") + t("Play", "播放");
}
function play() {
  stop();
  if (tick === steps) tick = 0;
  playing = true;
  $("play").innerHTML = icon("pause") + t("Pause", "暂停");
  timer = window.setInterval(() => {
    tick++;
    draw();
    if (tick >= steps) stop();
  }, 100 / speed);
}
function camera() {
  const el = $("surface"),
    p = new Map<number, number[]>();
  const dist = () => {
    const [a, b] = Array.from(p.values());
    return Math.hypot(a[0] - b[0], a[1] - b[1]);
  };
  const zoom = (ratio: number) =>
    (view.zoom = Math.min(3, Math.max(0.55, view.zoom * ratio)));
  el.onpointerdown = (e) => {
    el.setPointerCapture(e.pointerId);
    p.set(e.pointerId, [e.clientX, e.clientY]);
  };
  el.onlostpointercapture = (e) => {
    p.delete(e.pointerId);
  };
  el.onpointermove = (e) => {
    const old = p.get(e.pointerId);
    if (!old) return;
    const before = p.size === 2 ? dist() : 0;
    p.set(e.pointerId, [e.clientX, e.clientY]);
    if (before) zoom(dist() / before);
    else if (!view.flat) {
      view.angle -= (e.clientX - old[0]) * 0.009;
      view.tilt = Math.max(
        0.12,
        Math.min(1.54, view.tilt + (e.clientY - old[1]) * 0.009),
      );
    }
    draw();
  };
  el.onwheel = (e) => {
    e.preventDefault();
    zoom(Math.exp(-e.deltaY * 0.001));
    draw();
  };
}
function modal(title: string, body: string) {
  stop();
  const el = $("dialog") as HTMLDialogElement;
  el.innerHTML = `<div class="row"><h2>${title}</h2>${button("close", "close", t("Close", "关闭"), "")}</div>${body}`;
  click("close", () => el.close());
  el.showModal();
}
function cases() {
  modal(
    t("Failure cases", "失败实验"),
    [
      [
        t("Oscillation", "震荡"),
        t(
          "On a quadratic, α = 1/8 flips the sign of y at every GD step without reducing its size.",
          "二次函数上 α = 1/8，梯度下降每步翻转 y 的符号，振幅不变。",
        ),
      ],
      [
        t("Divergence", "发散"),
        t(
          "Increase α to 0.16. The steep axis now amplifies the error by 1.56× each step.",
          "将 α 提高到 0.16，梯度下降在陡峭方向上的误差每步放大到 1.56 倍。",
        ),
      ],
      [
        t("Heavy Ball · Period 3", "重球法 · 三周期"),
        t(
          "Start at 3.3 with α = 1/9, β = 4/9. After 60 steps, inspect the last three x values.",
          "从 3.3 出发，α = 1/9，β = 4/9。查看 60 步后的三个位置。",
        ),
      ],
    ]
      .map(
        ([a, b], i) =>
          `<button class="choice" id="preset${i}">${a}<small>${b}</small></button>`,
      )
      .join(""),
  );
  for (let i = 0; i < 3; i++) click("preset" + i, () => preset(i));
}
function preset(i: number) {
  s = i === 2 ? 3 : 2;
  lr = [0.125, 0.16, 1 / 9][i];
  beta = i === 2 ? 4 / 9 : 0.85;
  tick = [12, 36, 60][i];
  on = names.map((_, j) => (i === 2 ? j === 1 : j === 0));
  Object.assign(view, { angle: 0.51, tilt: 0.54, zoom: 1, flat: false });
  mount();
}
let toastTimer = 0;
function toast(msg: string) {
  clearTimeout(toastTimer);
  $("toast").textContent = msg;
  $("toast").hidden = false;
  toastTimer = window.setTimeout(() => ($("toast").hidden = true), 2500);
}
async function share() {
  const hash = new URLSearchParams({
    s: String(s),
    lr: String(lr),
    b: String(beta),
    m: String(on.reduce((n, a, i) => n + (a ? 1 << i : 0), 0)),
    t: String(tick),
    speed: String(speed),
    flat: view.flat ? "1" : "0",
    lang: zh ? "zh" : "en",
  });
  const local = location.protocol === "file:";
  const url = (local ? "" : location.href.split("#")[0]) + "#" + hash;
  if (!local)
    try {
      await navigator.clipboard.writeText(url);
      toast(t("Experiment link copied", "实验链接已复制"));
      return;
    } catch {}
  modal(
    t("Share experiment", "分享实验"),
    "<p>" +
      (local
        ? t(
            "Send the HTML file and this code. Paste the code here on the other device.",
            "请将 HTML 文件与下方代码一起发送，在另一台设备的此处粘贴代码。",
          )
        : t("Copy the experiment URL.", "复制实验链接。")) +
      '</p><input id="url" aria-label="URL">' +
      (local
        ? '<button id="load">' + t("Load code", "载入代码") + "</button>"
        : ""),
  );
  input("url").value = url;
  input("url").select();
  if (local)
    click("load", () => {
      location.hash = input("url").value.split("#").at(-1)!;
      location.reload();
    });
}
window.onhashchange = () => location.reload();
window.onresize = () => draw();
window.onkeydown = (e) => {
  if (e.key === "Escape")
    $("surface").closest(".arena")?.classList.remove("big");
  if (e.key === "Escape") draw();
};
mount();
