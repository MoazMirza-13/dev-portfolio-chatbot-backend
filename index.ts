import express, { Request, Response } from "express";
import cors from "cors";
import dotenv from "dotenv";
import { GoogleGenAI } from "@google/genai";

dotenv.config();
const app = express();
const port = process.env.PORT || 3001;

app.use(express.json());
app.use(cors({ origin: "*" }));

const apiKey = process.env.GEMINI_API_KEY;

if (!apiKey) {
  throw new Error("GEMINI_API_KEY is not set");
}

app.get("/", (req: Request, res: Response) => {
  res.send("✅ Chatbot Backend Server is running");
});

app.post("/api/ai", async (req: Request, res: Response) => {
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
    const err = error as Error;
    console.error("Gemini error:", err.message);
    res.status(500).json({
      error: "Failed to generate content",
      details: err.message,
    });
  }
});

app.listen(port, () => {
  console.log(`Server running on http://localhost:${port}`);
});
