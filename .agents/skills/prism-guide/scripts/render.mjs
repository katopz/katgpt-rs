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
