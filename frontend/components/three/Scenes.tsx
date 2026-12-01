"use client";

// The 3D views of a run's results: bars (models, columns, drift), points (groups, unusual rows)
// and series (forecasts, one lane per series). Loaded only when a run page shows one.

import { Html, Line, OrbitControls } from "@react-three/drei";
import { Canvas, useFrame, useThree, type ThreeEvent } from "@react-three/fiber";
import { useEffect, useLayoutEffect, useMemo, useRef, useState, type MutableRefObject } from "react";
import * as THREE from "three";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";
import type { Bar, Visual } from "@/lib/types";
import { num } from "@/lib/format";
import { seriesColor, usePalette, useReducedMotionPref, type Palette, type Tone } from "./theme";

type Bars = Extract<Visual, { type: "bars" }>;
type Points = Extract<Visual, { type: "points" }>;
type Series = Extract<Visual, { type: "series" }>;

function Tip({ position, title, detail }: { position: [number, number, number]; title: string; detail?: string }) {
  return (
    <Html position={position} zIndexRange={[20, 0]} style={{ pointerEvents: "none" }}>
      <div className="tip">
        <b>{title}</b>
        {detail}
      </div>
    </Html>
  );
}

// --- fixed labels: drawn as plain HTML on top of the canvas, moved each frame -------------------------

interface Label {
  text: string;
  at: [number, number, number];
  style?: "below" | "right" | "left";
}

function Projector({ labels, refs }: { labels: Label[]; refs: MutableRefObject<(HTMLDivElement | null)[]> }) {
  const { camera, size } = useThree();
  const v = useMemo(() => new THREE.Vector3(), []);
  useFrame(() => {
    labels.forEach((label, i) => {
      const el = refs.current[i];
      if (!el) return;
      v.set(...label.at).project(camera);
      const hidden = v.z > 1;
      el.style.visibility = hidden ? "hidden" : "visible";
      el.style.left = `${((v.x + 1) / 2) * size.width}px`;
      el.style.top = `${((1 - v.y) / 2) * size.height}px`;
    });
  });
  return null;
}

function LabelLayer({ labels, refs }: { labels: Label[]; refs: MutableRefObject<(HTMLDivElement | null)[]> }) {
  return (
    <div style={{ position: "absolute", inset: 0, pointerEvents: "none", overflow: "hidden" }} aria-hidden="true">
      {labels.map((label, i) => (
        <div
          key={`${label.text}-${i}`}
          ref={(el) => {
            refs.current[i] = el;
          }}
          className={label.style === "left" ? "axis-label left" : "axis-label"}
          style={{
            position: "absolute",
            visibility: "hidden",
            transform:
              label.style === "below"
                ? "translate(-100%, 4px) rotate(-38deg)"
                : label.style === "right"
                  ? "translate(8px, -50%)"
                  : undefined,
            transformOrigin: label.style === "below" ? "100% 0" : undefined,
          }}
        >
          {label.text}
        </div>
      ))}
    </div>
  );
}

// A stage taller than it is wide (the hero on a phone) zooms out, so the scene keeps the width it has on a
// square stage instead of being cropped at the sides.
function KeepWidth() {
  const { camera, size } = useThree();
  useEffect(() => {
    if (!(camera instanceof THREE.PerspectiveCamera)) return;
    camera.zoom = size.width < size.height ? (0.9 * size.width) / size.height : 1;
    camera.updateProjectionMatrix();
  }, [camera, size.width, size.height]);
  return null;
}

// --- bars ------------------------------------------------------------------------------------------

const HEIGHT = 3.2;

function barColor(p: Palette, bar: Bar) {
  if (bar.tone === "best" || bar.tone === "picked") return p.highlight;
  if (bar.tone === "warn") return p.warn;
  if (bar.tone === "bad") return p.bad;
  return p.other;
}

function shortLabel(text: string, max = 22) {
  return text.length > max ? `${text.slice(0, max - 1)}…` : text;
}

function barLayout(visual: Bars) {
  const top = Math.max(...visual.bars.map((b) => Math.abs(b.value)), ...(visual.lines || []).map((l) => Math.abs(l.value)), 1e-9);
  const gap = 0.75;
  const width = visual.bars.length * gap;
  return {
    gap,
    width,
    origin: [-width / 2 + gap / 2, -1.6, 0] as [number, number, number],
    scale: (v: number) => Math.max(0.03, (Math.max(v, 0) / top) * HEIGHT),
  };
}

// `key`: only the bars that carry the story (the winner, and the simple guess it is measured against) are
// named; the rest are named on hover. The home page's hero uses it, so the names never pile up as it turns.
function barLabels(visual: Bars, key = false): Label[] {
  const { gap, width, origin, scale } = barLayout(visual);
  const every = visual.bars.length > 14 ? 2 : 1;
  const labels: Label[] = visual.bars
    .map((bar, i) => ({ bar, i }))
    .filter(({ bar, i }) => (key ? bar.tone === "bad" : i % every === 0) || bar.tone === "best" || bar.tone === "picked")
    .map(({ bar, i }) => ({ text: shortLabel(bar.label), at: [origin[0] + i * gap, origin[1] - 0.05, 0.3], style: "below" }));
  for (const line of visual.lines || []) {
    labels.push({ text: `${line.label}: ${num(line.value)}`, at: [origin[0] + width - gap / 2, origin[1] + scale(line.value), 0], style: "right" });
  }
  return labels;
}

// The grow-in on the home page: every model's bar rises from the floor in turn, as a plain bar, and
// once the last score is in, the winner takes its colour. It runs once, on the render clock.
const RISE_DELAY = 0.2; // seconds before the first bar moves
const RISE_STEP = 0.065; // between one bar and the next
const RISE = 0.7; // one bar's rise
const CROWN = 0.55; // the winner's colour change, starting as the last bar settles
const CROWN_LEAD = 0.3; // how long before the last bar lands the crown begins
const GLINT = 1.5; // a light passing across the winner's metal face as it is crowned
// The materials: the plain bars are matte, like glazed ceramic; the winner is brushed coral-copper metal,
// lit by a soft studio room that three.js builds in the page (nothing is downloaded).
const MATTE = { roughness: 0.82, metalness: 0 };
const METAL = { roughness: 0.2, metalness: 0.88 };
const easeOut = (u: number) => 1 - Math.pow(1 - u, 4);
const easeInOut = (u: number) => (u < 0.5 ? 8 * u ** 4 : 1 - Math.pow(-2 * u + 2, 4) / 2);
const clamp01 = (u: number) => Math.min(1, Math.max(0, u));

// Every bar is shaded from its foot to its top: dim where it meets the floor, full colour at the top, so the
// bars rise out of the floor's shadow rather than standing on it. Vertex colours multiply the material's.
function gradedBox(w: number, h: number, foot: [number, number, number]) {
  const geometry = new THREE.BoxGeometry(w, h, w);
  const position = geometry.getAttribute("position");
  const colors = new Float32Array(position.count * 3);
  for (let i = 0; i < position.count; i++) {
    const k = Math.pow(clamp01(position.getY(i) / h + 0.5), 0.8); // 0 at the foot, 1 at the top
    colors[i * 3] = foot[0] + (1 - foot[0]) * k;
    colors[i * 3 + 1] = foot[1] + (1 - foot[1]) * k;
    colors[i * 3 + 2] = foot[2] + (1 - foot[2]) * k;
  }
  geometry.setAttribute("color", new THREE.BufferAttribute(colors, 3));
  return geometry;
}

function BarsView({ visual, palette, grow, begin, onCrown }: { visual: Bars; palette: Palette; grow?: boolean; begin?: boolean; onCrown?: () => void }) {
  const [hover, setHover] = useState<number | null>(null);
  const [grown, setGrown] = useState(false);
  const bars = visual.bars;
  const { gap, width, origin, scale } = barLayout(visual);
  const meshes = useRef<(THREE.Mesh | null)[]>([]);
  const start = useRef<number | null>(null);
  const glint = useRef<THREE.PointLight>(null);
  const crownedOnce = useRef(false);
  const winner = bars.findIndex((b) => b.tone === "best");
  // the foot of every bar sinks toward the floor's colour; deeper on a dark ground
  const geometries = useMemo(() => {
    const foot: [number, number, number] = palette.dark ? [0.5, 0.56, 0.72] : [0.72, 0.74, 0.8];
    const { scale: height } = barLayout(visual);
    return visual.bars.map((bar) => gradedBox(0.5, height(bar.value), foot));
  }, [visual, palette.dark]);
  useEffect(() => () => geometries.forEach((g) => g.dispose()), [geometries]);
  useEffect(() => {
    // a scene that does not grow is crowned from the start
    if (!grow && !crownedOnce.current) {
      crownedOnce.current = true;
      onCrown?.();
    }
  }, [grow, onCrown]);
  const plain = useMemo(() => new THREE.Color(palette.other), [palette.other]);
  const crown = useMemo(() => new THREE.Color(palette.highlight), [palette.highlight]);
  const gl = useThree((state) => state.gl);
  const studio = useMemo(() => {
    const pmrem = new THREE.PMREMGenerator(gl);
    const texture = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    pmrem.dispose();
    return texture;
  }, [gl]);
  useEffect(() => () => studio.dispose(), [studio]);
  useFrame(({ clock }) => {
    if (!grow || grown || !begin) return; // the clock starts once the scene is on screen
    if (start.current === null) start.current = clock.elapsedTime;
    const t = clock.elapsedTime - start.current;
    const landed = RISE_DELAY + (bars.length - 1) * RISE_STEP + RISE;
    const crowned = landed - CROWN_LEAD;
    if (t >= crowned && !crownedOnce.current) {
      crownedOnce.current = true;
      onCrown?.();
    }
    // the glint: a warm light crosses in front of the winner, left to right, and the studio's reflection
    // slides across its faces with it
    const g = clamp01((t - crowned - CROWN * 0.35) / GLINT);
    const light = glint.current;
    if (light && winner >= 0) {
      const h = scale(bars[winner].value);
      light.position.set(winner * gap - 0.55 + 0.65 * easeInOut(g), h * (0.75 - 0.3 * g), 0.62);
      light.intensity = Math.sin(Math.PI * g) * 4.5;
    }
    bars.forEach((bar, i) => {
      const mesh = meshes.current[i];
      if (!mesh) return;
      const k = Math.max(0.001, easeOut(clamp01((t - RISE_DELAY - i * RISE_STEP) / RISE)));
      mesh.scale.y = k;
      mesh.position.y = (scale(bar.value) * k) / 2;
      if (bar.tone === "best") {
        // crowned: the colour and the metal arrive together
        const c = easeOut(clamp01((t - crowned) / CROWN));
        const material = mesh.material as THREE.MeshStandardMaterial;
        material.color.lerpColors(plain, crown, c);
        material.metalness = MATTE.metalness + (METAL.metalness - MATTE.metalness) * c;
        material.roughness = MATTE.roughness + (METAL.roughness - MATTE.roughness) * c;
        material.envMapIntensity = c * 1.25;
        material.envMapRotation.y = (1 - easeInOut(g)) * -1.4;
      }
    });
    if (t >= Math.max(landed, crowned + CROWN * 0.35 + GLINT)) {
      if (light) light.intensity = 0;
      setGrown(true);
    }
  });
  return (
    <group position={origin}>
      {bars.map((bar, i) => {
        const h = scale(bar.value);
        const waiting = Boolean(grow && !grown); // before the first frame moves it, a growing bar sits flat on the floor
        return (
          <group key={bar.label} position={[i * gap, 0, 0]}>
            <mesh
              ref={(m) => {
                meshes.current[i] = m;
              }}
              position={[0, waiting ? 0 : h / 2, 0]}
              scale={[1, waiting ? 0.001 : 1, 1]}
              onPointerOver={(e: ThreeEvent<PointerEvent>) => {
                e.stopPropagation();
                setHover(i);
              }}
              onPointerOut={() => setHover((v) => (v === i ? null : v))}
            >
              <primitive object={geometries[i]} attach="geometry" />
              <meshStandardMaterial
                vertexColors
                color={waiting && bar.tone === "best" ? palette.other : barColor(palette, bar)}
                {...(bar.tone === "best" && !waiting ? METAL : MATTE)}
                envMap={bar.tone === "best" ? studio : null}
                envMapIntensity={bar.tone === "best" && !waiting ? 1.25 : 0}
                emissive={hover === i ? barColor(palette, bar) : "#000000"}
                emissiveIntensity={hover === i ? 0.35 : 0}
              />
            </mesh>
            {hover === i ? <Tip position={[0, h + 0.2, 0]} title={bar.label} detail={`${visual.value_label}: ${num(bar.value)}${bar.note ? ` · ${bar.note}` : ""}`} /> : null}
          </group>
        );
      })}
      {(visual.lines || []).map((line) => {
        const y = scale(line.value);
        return (
          <Line key={line.label} points={[[-gap, y, 0], [width - gap / 2, y, 0]]} color={palette.ink2} lineWidth={1.5} dashed dashSize={0.18} gapSize={0.12} />
        );
      })}
      {grow ? <pointLight ref={glint} color="#ffe6d8" intensity={0} distance={1.25} decay={2} /> : null}
      <mesh rotation={[-Math.PI / 2, 0, 0]} position={[width / 2 - gap / 2, -0.001, 0]}>
        <planeGeometry args={[width + gap, 2.2]} />
        <meshBasicMaterial color={palette.line} transparent opacity={palette.dark ? 0.5 : 0.7} depthWrite={false} />
      </mesh>
    </group>
  );
}

// --- points ----------------------------------------------------------------------------------------

function normalise(values: number[]) {
  const sorted = [...values].sort((a, b) => a - b);
  const q = (p: number) => sorted[Math.min(sorted.length - 1, Math.floor(p * sorted.length))] ?? 0;
  const lo = q(0.02);
  const hi = q(0.98);
  const mid = (lo + hi) / 2;
  const half = Math.max((hi - lo) / 2, 1e-9);
  return values.map((v) => Math.max(-1.6, Math.min(1.6, (v - mid) / half)) * 2.2);
}

function PointsView({ visual, palette }: { visual: Points; palette: Palette }) {
  const mesh = useRef<THREE.InstancedMesh>(null);
  const [hover, setHover] = useState<number | null>(null);
  const flagged = Boolean(visual.size);
  const positions = useMemo(() => {
    const x = normalise(visual.x);
    const y = normalise(visual.y);
    const z = visual.z.some((v) => v !== 0) ? normalise(visual.z) : visual.z.map(() => 0);
    return x.map((_, i) => [x[i], y[i], z[i]] as [number, number, number]);
  }, [visual]);

  useLayoutEffect(() => {
    if (!mesh.current) return;
    const matrix = new THREE.Matrix4();
    const color = new THREE.Color();
    positions.forEach((p, i) => {
      const big = flagged && visual.group[i] === 1;
      const s = big ? 1.9 : 1;
      matrix.makeScale(s, s, s).setPosition(...p);
      mesh.current!.setMatrixAt(i, matrix);
      color.set(flagged ? (big ? palette.highlight : palette.other) : seriesColor(palette, visual.group[i]));
      mesh.current!.setColorAt(i, color);
    });
    mesh.current.instanceMatrix.needsUpdate = true;
    if (mesh.current.instanceColor) mesh.current.instanceColor.needsUpdate = true;
  }, [positions, palette, visual, flagged]);

  return (
    <group>
      <instancedMesh
        ref={mesh}
        args={[undefined, undefined, positions.length]}
        onPointerMove={(e: ThreeEvent<PointerEvent>) => {
          e.stopPropagation();
          if (e.instanceId !== undefined) setHover(e.instanceId);
        }}
        onPointerOut={() => setHover(null)}
      >
        <sphereGeometry args={[0.055, 10, 8]} />
        <meshStandardMaterial roughness={0.45} metalness={0.05} transparent opacity={flagged ? 0.9 : 0.92} />
      </instancedMesh>
      {hover !== null ? <Tip position={positions[hover]} title={visual.groups[visual.group[hover]]} detail={visual.hover?.[hover]} /> : null}
      <gridHelper args={[7, 14, palette.line, palette.line]} position={[0, -2.6, 0]} />
    </group>
  );
}

// --- series ----------------------------------------------------------------------------------------

function seriesLayout(visual: Series) {
  const lanes = visual.lanes.slice(0, 6);
  const all = lanes.flatMap((l) => [...l.history.y, ...l.forecast.y, ...(l.forecast.lower || []), ...(l.forecast.upper || [])]).filter(Number.isFinite);
  const lo = Math.min(...all, 0);
  const hi = Math.max(...all, 1e-9);
  const times = lanes.flatMap((l) => [...l.history.x, ...l.forecast.x]);
  const t0 = Math.min(...times);
  const t1 = Math.max(...times, t0 + 1);
  const X = (t: number) => ((t - t0) / (t1 - t0)) * 8 - 4;
  const Y = (v: number) => ((v - lo) / (hi - lo)) * 3 - 1.6;
  const depth = 1.3;
  const laneZ = (li: number) => (li - (lanes.length - 1) / 2) * depth;
  return { lanes, X, Y, lo, depth, laneZ };
}

function seriesLabels(visual: Series): Label[] {
  const { lanes, X, Y, lo, laneZ } = seriesLayout(visual);
  return lanes.map((lane, li) => ({
    text: shortLabel(lane.name, 18),
    at: [X(lane.history.x[0] ?? 0) - 0.15, Y(lane.history.y[0] ?? lo), laneZ(li)],
    style: "left",
  }));
}

function SeriesView({ visual, palette }: { visual: Series; palette: Palette }) {
  const [hover, setHover] = useState<string | null>(null);
  const { lanes, X, Y, depth, laneZ } = seriesLayout(visual);
  return (
    <group>
      {lanes.map((lane, li) => {
        const z = laneZ(li);
        const history = lane.history.x.map((t, i) => [X(t), Y(lane.history.y[i]), z] as [number, number, number]);
        const lastHistory = history[history.length - 1];
        const forecast = [...(lastHistory ? [lastHistory] : []), ...lane.forecast.x.map((t, i) => [X(t), Y(lane.forecast.y[i]), z] as [number, number, number])];
        let band: THREE.BufferGeometry | null = null;
        if (lane.forecast.lower && lane.forecast.upper && lane.forecast.x.length > 1) {
          const vertices: number[] = [];
          for (let i = 0; i < lane.forecast.x.length - 1; i++) {
            const a = X(lane.forecast.x[i]);
            const b = X(lane.forecast.x[i + 1]);
            const al = Y(lane.forecast.lower[i]);
            const au = Y(lane.forecast.upper[i]);
            const bl = Y(lane.forecast.lower[i + 1]);
            const bu = Y(lane.forecast.upper[i + 1]);
            vertices.push(a, al, z, b, bl, z, b, bu, z, a, al, z, b, bu, z, a, au, z);
          }
          band = new THREE.BufferGeometry();
          band.setAttribute("position", new THREE.Float32BufferAttribute(vertices, 3));
        }
        const on = hover === lane.name;
        const end = lane.forecast.y.length - 1;
        return (
          <group key={lane.name} onPointerOver={(e) => (e.stopPropagation(), setHover(lane.name))} onPointerOut={() => setHover(null)}>
            {history.length > 1 ? <Line points={history} color={palette.ink2} lineWidth={on ? 2.5 : 1.6} /> : null}
            {forecast.length > 1 ? <Line points={forecast} color={palette.highlight} lineWidth={on ? 3.2 : 2.2} /> : null}
            {band ? (
              <mesh geometry={band}>
                <meshBasicMaterial color={palette.highlight} transparent opacity={on ? 0.32 : 0.2} side={THREE.DoubleSide} depthWrite={false} />
              </mesh>
            ) : null}
            {on && end >= 0 ? (
              <Tip
                position={forecast[forecast.length - 1]}
                title={lane.name}
                detail={`${visual.value_label} at the end: ${num(lane.forecast.y[end])}${lane.forecast.lower && lane.forecast.upper ? ` (${num(lane.forecast.lower[end])} – ${num(lane.forecast.upper[end])})` : ""}`}
              />
            ) : null}
          </group>
        );
      })}
      <mesh rotation={[-Math.PI / 2, 0, 0]} position={[0, -1.62, 0]}>
        <planeGeometry args={[9, lanes.length * depth + 0.6]} />
        <meshBasicMaterial color={palette.line} transparent opacity={palette.dark ? 0.4 : 0.6} depthWrite={false} />
      </mesh>
    </group>
  );
}

export default function Scenes({
  visual,
  tone,
  spin,
  far = 1,
  grow,
  begin = true,
  keyLabels,
  lift = 0,
  onReady,
  onCrown,
}: {
  visual: Visual;
  tone?: Tone;
  spin?: boolean;
  far?: number;
  grow?: boolean;
  begin?: boolean;
  keyLabels?: boolean; // name only the winner and the simple guess
  lift?: number; // raise the scene in its frame (camera and target move down together), clearing room below it
  onReady?: () => void;
  onCrown?: () => void; // the winner has its colour (at once, unless it grows)
}) {
  const palette = usePalette(tone);
  const still = useReducedMotionPref();
  const labels = useMemo(() => (visual.type === "bars" ? barLabels(visual, keyLabels) : visual.type === "series" ? seriesLabels(visual) : []), [visual, keyLabels]);
  const labelRefs = useRef<(HTMLDivElement | null)[]>([]);
  if (!palette) return null;
  const base: [number, number, number] = visual.type === "series" ? [0, 2.6, 7.5] : visual.type === "points" ? [4.8, 3.2, 6.4] : [0, 2.2, 8.2];
  const camera = base.map((v) => v * far) as [number, number, number]; // `far` > 1 backs the camera off (a narrow stage)
  camera[1] -= lift;
  return (
    <div style={{ position: "absolute", inset: 0 }}>
    <Canvas camera={{ position: camera, fov: 42 }} dpr={[1, 2]} gl={{ antialias: true, alpha: true }} onCreated={() => onReady?.()}>
      <Projector labels={labels} refs={labelRefs} />
      <KeepWidth />
      <ambientLight intensity={palette.dark ? 0.7 : 0.95} />
      <directionalLight position={[4, 8, 6]} intensity={palette.dark ? 1.4 : 1.1} />
      <directionalLight position={[-6, 3, -4]} intensity={0.35} />
      {visual.type === "bars" ? <BarsView visual={visual} palette={palette} grow={grow && !still} begin={begin} onCrown={onCrown} /> : null}
      {visual.type === "points" ? <PointsView visual={visual} palette={palette} /> : null}
      {visual.type === "series" ? <SeriesView visual={visual} palette={palette} /> : null}
      <OrbitControls
        makeDefault
        target={[0, -lift, 0]}
        enablePan={false}
        minDistance={4}
        maxDistance={16 * far}
        maxPolarAngle={Math.PI / 2.05}
        autoRotate={(spin ?? visual.type === "points") && !still}
        autoRotateSpeed={0.6}
      />
    </Canvas>
    <LabelLayer labels={labels} refs={labelRefs} />
    </div>
  );
}
