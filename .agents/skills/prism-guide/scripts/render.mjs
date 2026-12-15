import { readFileSync, writeFileSync } from "node:fs";
const [input, output] = process.argv.slice(2);
if (input === "--extract") {
  const match = readFileSync(output, "utf8").match(
    /<script id="guide-data" type="application\/json">([^<]*)</,
  );
  if (!match) throw Error("Guide data missing");
  console.log(JSON.stringify(JSON.parse(match[1]), null, 2));
  process.exitCode = 0;
} else {
  const data = JSON.parse(readFileSync(input, "utf8"));
  if (!data.name || data.views?.length !== 4)
    throw Error("Expected name and four views");
  for (const { tab, title, sub, doc, steps } of data.views) {
    if (
      !tab ||
      !title ||
      !sub ||
      !Array.isArray(steps) ||
      steps.length < 3 ||
      steps.length > 8 ||
      steps.some(
        (row) =>
          row.length !== 3 ||
          row.some((s) => typeof s !== "string" || !s.trim()),
      )
    )
      throw Error("Incomplete view " + tab);
    for (const path of [doc, ...steps.map((row) => row[2])])
      if (!/^[\w./-]+$/.test(path) || path.startsWith("/"))
        throw Error("Use relative file links");
  }
  if (data.inference) {
    const { corpus, module, source } = data.inference;
    const count =
      typeof corpus === "string" &&
      corpus.toLowerCase().match(/[\p{L}\p{N}_]+/gu)?.length;
    if (
      !count ||
      count < 10 ||
      count > 8192 ||
      !source ||
      !/^[\w./-]+$/.test(source) ||
      source.startsWith("/")
    )
      throw Error("Expected 10–8192 words and a relative adapter source path");
    const model = data.inference.moka;
    if (
      model &&
      (typeof model.source !== "string" ||
        !/^[\w./-]+$/.test(model.source) ||
        model.source.startsWith("/") ||
        typeof model.notice !== "string" ||
        !model.notice.includes("Copyright"))
    )
      throw Error("Expected a relative network source and Moka license");
    const bytes = Buffer.from(module, "base64");
    if (bytes.toString("base64") !== module)
      throw Error("Expected canonical base64");
    const wasm = new WebAssembly.Module(bytes);
    const names = new Set(
      WebAssembly.Module.exports(wasm)
        .filter((e) => e.kind === "function")
        .map((e) => e.name),
    );
    if (
      WebAssembly.Module.imports(wasm).length ||
      [
        ...(model ? ["go_play", "go_logit", "go_stone"] : []),
        "reset",
        "add_word",
        "fit",
        "infer",
        "candidate",
        "probability",
        "feature",
        "nodes",
      ].some((name) => !names.has(name))
    )
      throw Error("Expected a self-contained guide inference adapter");
  }
  const page = readFileSync(
    new URL("../assets/page.html", import.meta.url),
    "utf8",
  );
  writeFileSync(
    output,
    page.replace("__GUIDE_DATA__", () =>
      JSON.stringify(data).replaceAll("<", "\\u003c"),
    ),
  );
}
