const express = require("express");
const { GoogleGenAI } = require("@google/genai");
require("dotenv").config();

const app = express();
const port = process.env.PORT || 3001;

app.use(express.json());

const apiKey = process.env.GEMINI_API_KEY;

if (!apiKey) {
  throw new Error("GEMINI_API_KEY is not set");
}

const cors = require("cors");
app.use(cors({ origin: "*" }));

app.get("/", (req, res) => {
  res.send("✅ Chatbot Backend Server is running");
});

app.post("/api/gemini-proxy", async (req, res) => {
  const { model, contents, config } = req.body;

  if (!model || !contents) {
    return res.status(400).json({ error: "Missing required parameters" });
  }

  try {
    const genAI = new GoogleGenAI({ apiKey });

    const response = await genAI.models.generateContent({
      model,
      contents,
      config,
    });

    res.status(200).json(response);
  } catch (error) {
    console.error("Gemini error:", error.message);
    res
      .status(500)
      .json({ error: "Failed to generate content", details: error.message });
  }
});

app.listen(port, () => {
  console.log(`Server running on http://localhost:${port}`);
});
