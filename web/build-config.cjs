const fs = require("node:fs");
const path = require("node:path");

const key = process.env.FIREBASE_API_KEY;
if (!key) throw new Error("FIREBASE_API_KEY is missing");

fs.writeFileSync(
  path.join(__dirname, "firebase-key.js"),
  `export default ${JSON.stringify(key)};\n`
);