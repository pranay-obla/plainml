"use client";

import { useEffect, useState } from "react";

// Categorical colors for groups, in a fixed order: neighbours are at least 15 apart in OKLab, and at least
// 8 apart under simulated deuteranopia and protanopia. A seventh group onwards shares "other".
const SERIES = {
  light: ["#c98500", "#c2417a", "#2a78d6", "#1baf7a", "#6250d6", "#d9553f"],
  dark: ["#c98500", "#d55181", "#3987e5", "#199e70", "#9085e9", "#f7745d"],
  // on the navy band: no dark blues; cream and light hues that read on #142f5b. Coral, the accent, comes last in
  // every list, so it only colours a group when there are six
  band: ["#fbf4e6", "#8fd0ff", "#ffe08a", "#d4b8ff", "#7be0b0", "#f7745d"],
};

export interface Palette {
  dark: boolean;
  bg: string;
  surface: string;
  ink: string;
  ink2: string;
  muted: string;
  line: string;
  highlight: string; // the one bar or point that matters most
  gold: string;
  warn: string;
  bad: string;
  series: string[];
  other: string;
}

function isDark(): boolean {
  const theme = document.documentElement.dataset.theme;
  if (theme) return theme === "dark";
  return window.matchMedia("(prefers-color-scheme: dark)").matches;
}

export type Tone = "light" | "dark" | "band";

function palette(tone?: Tone): Palette {
  // "band": drawn on the home page's navy hero, cream bars and a coral-copper winner on a deeper navy floor;
  // "bad" (the simple guess) is a cool steel blue, so the bar the winner is measured against stays visible
  if (tone === "band")
    return { dark: true, bg: "#142f5b", surface: "#0c1d40", ink: "#fbf4e6", ink2: "#c0d3e8", muted: "#8fa6c2", line: "#061431", highlight: "#f7745d", gold: "#f7745d", warn: "#ffb020", bad: "#8ea6cc", series: SERIES.band, other: "#eee8dc" };
  const dark = tone ? tone === "dark" : isDark();
  return dark
    ? { dark, bg: "#060d1a", surface: "#121d30", ink: "#f8f1e3", ink2: "#d7d0c3", muted: "#5d6a80", line: "#22304a", highlight: "#f7745d", gold: "#f7745d", warn: "#ffb020", bad: "#ff4d7a", series: SERIES.dark, other: "#7d8799" }
    : { dark, bg: "#fcf7eb", surface: "#f5edde", ink: "#0d1a32", ink2: "#394860", muted: "#b3b5b6", line: "#e3dccf", highlight: "#e0604a", gold: "#e0604a", warn: "#9a5b00", bad: "#b0203f", series: SERIES.light, other: "#8f96a3" };
}

export function seriesColor(p: Palette, index: number): string {
  return index < p.series.length ? p.series[index] : p.other;
}

/** The current theme's colors, updated when the theme changes; `tone` fixes them (a scene drawn on a
 *  coloured ground, like the home page's navy hero). */
export function usePalette(tone?: Tone): Palette | null {
  const [value, setValue] = useState<Palette | null>(null);
  useEffect(() => {
    const update = () => setValue(palette(tone));
    update();
    const media = window.matchMedia("(prefers-color-scheme: dark)");
    media.addEventListener("change", update);
    window.addEventListener("plainml-theme", update);
    return () => {
      media.removeEventListener("change", update);
      window.removeEventListener("plainml-theme", update);
    };
  }, [tone]);
  return value;
}

export function useReducedMotionPref(): boolean {
  const [reduce, setReduce] = useState(false);
  useEffect(() => {
    const media = window.matchMedia("(prefers-reduced-motion: reduce)");
    const update = () => setReduce(media.matches);
    update();
    media.addEventListener("change", update);
    return () => media.removeEventListener("change", update);
  }, []);
  return reduce;
}

export function hasWebGL(): boolean {
  try {
    const canvas = document.createElement("canvas");
    return Boolean(canvas.getContext("webgl2") || canvas.getContext("webgl"));
  } catch {
    return false;
  }
}

/** Whether an element is on screen, so scenes stop drawing when scrolled away. */
export function useOnScreen(ref: React.RefObject<Element | null>): boolean {
  const [visible, setVisible] = useState(true);
  useEffect(() => {
    if (!ref.current) return;
    const observer = new IntersectionObserver(([entry]) => setVisible(entry.isIntersecting), { rootMargin: "100px" });
    observer.observe(ref.current);
    return () => observer.disconnect();
  }, [ref]);
  return visible;
}
