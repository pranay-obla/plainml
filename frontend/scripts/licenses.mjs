// Writes out/licenses.txt: the licence texts of everything in the built website that others wrote.
// The site ships inside the Python package, so their licences have to travel with it.
// Run by `npm run build`, after `next build`. The texts come from node_modules, so they follow the
// lockfile. licenses/ holds the ones that aren't there: the fonts, and packages published without a file.
import { existsSync, readFileSync, readdirSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const read = (...path) => readFileSync(join(root, ...path), "utf8").replace(/\r\n/g, "\n").trim();
const isLicence = (name) => /^(licen[cs]e|copying|notice)/i.test(name);

const parts = [
  ["Fonts: Bricolage Grotesque, Instrument Sans, JetBrains Mono", read("licenses", "fonts.txt")],
  ["Anatomy kit (draws the card sorter on the home page)", read("scripts", "heldout", "LICENSE")],
  ["core-js (part of Next.js's polyfills for old browsers)", read("licenses", "core-js.txt")],
];

// Every package the site depends on, whether or not a page ends up using it. Types never ship.
const { packages } = JSON.parse(read("package-lock.json"));
for (const [path, info] of Object.entries(packages)) {
  if (!path || info.dev || info.optional || info.devOptional || path.includes("node_modules/@types/")) continue;
  const name = path.split("node_modules/").pop();
  const file = readdirSync(join(root, path)).filter(isLicence).sort();
  const own = join("licenses", `${name.replace("@", "").replace("/", "-")}.txt`);
  let text;
  if (file.length) text = file.map((f) => read(path, f)).join("\n\n");
  else if (existsSync(join(root, own))) text = read(own);
  else {
    const { author, homepage } = JSON.parse(read(path, "package.json"));
    const by = typeof author === "string" ? author : author?.name;
    text = `Licence: ${info.license ?? "see the package"}. The package has no licence file.`;
    text += `${by ? `\nAuthor: ${by}` : ""}\n${homepage ?? `https://www.npmjs.com/package/${name}`}`;
  }
  parts.push([`${name} ${info.version}`, text]);
}

// Next.js carries its own copies of React and a few helpers
const compiled = join("node_modules", "next", "dist", "compiled");
for (const name of ["process", "react", "react-dom", "react-server-dom-turbopack", "scheduler"]) {
  if (existsSync(join(root, compiled, name, "LICENSE"))) {
    parts.push([`${name} (the copy inside Next.js)`, read(compiled, name, "LICENSE")]);
  }
}

// Identical texts are printed once, under all the names they cover
const names = new Map();
for (const [name, text] of parts) names.set(text, [...(names.get(text) ?? []), name]);
const line = "=".repeat(80);
const intro = `plainml is MIT licensed (https://github.com/pranay-obla/plainml/blob/main/LICENSE).
Its website is built with the fonts and packages below. Each belongs to its authors and keeps its own licence.
The Python, NumPy, pandas and scikit-learn logos belong to their projects and only show what plainml works with.`;
const body = [...names].map(([text, who]) => `${line}\n${who.join("\n")}\n${line}\n\n${text}`);
writeFileSync(join(root, "out", "licenses.txt"), `${[intro, ...body].join("\n\n")}\n`);
console.log(`Wrote the licences of ${parts.length} packages and fonts to out/licenses.txt`);
