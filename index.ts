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
  const { model, contents, config, stream } = req.body;

  if (!model || !contents) {
    return res.status(400).json({ error: "Missing required parameters" });
  }

  try {
    const genAI = new GoogleGenAI({ apiKey });

    if (stream) {
      const responseStream = await genAI.models.generateContentStream({
        model,
        contents,
        config,
      });
      const iterator = responseStream[Symbol.asyncIterator]();

      // Wait for the first chunk so model errors still return a normal error
      // response and the frontend can try its next configured model.
      const first = await iterator.next();

      res.status(200);
      res.setHeader("Content-Type", "text/event-stream");
      res.setHeader("Cache-Control", "no-cache, no-transform");
      res.setHeader("Connection", "keep-alive");
      res.setHeader("X-Accel-Buffering", "no");
      res.flushHeaders();

      let clientClosed = false;
      const send = (data: unknown) => {
        if (!clientClosed && !res.writableEnded) {
          res.write(`data: ${JSON.stringify(data)}\n\n`);
        }
      };

      const heartbeat = setInterval(() => {
        if (!clientClosed && !res.writableEnded) {
          res.write(": keep-alive\n\n");
        }
      }, 15000);

      res.on("close", () => {
        clientClosed = true;
        clearInterval(heartbeat);
        void iterator.return?.(undefined);
      });

      try {
        let chunk = first;
        while (!chunk.done && !clientClosed && !res.writableEnded) {
          const parts = chunk.value.candidates?.[0]?.content?.parts;
          if (parts?.length) send({ parts });
          chunk = await iterator.next();
        }

        if (!clientClosed && !res.writableEnded) send({ done: true });
      } catch (streamError) {
        console.error("Gemini stream error:", (streamError as Error).message);
        if (!clientClosed && !res.writableEnded) {
          send({ error: "Stream interrupted" });
        }
      } finally {
        clearInterval(heartbeat);
        if (!res.writableEnded) res.end();
      }
      return;
    }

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
