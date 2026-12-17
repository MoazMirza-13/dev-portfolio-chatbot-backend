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

type GeminiStreamChunk = {
  candidates?: Array<{
    content?: {
      parts?: unknown[];
    };
  }>;
  error?: {
    message?: string;
  };
};

function toGeminiRestBody(
  contents: unknown,
  config: unknown,
): Record<string, unknown> {
  const source = (config ?? {}) as Record<string, unknown>;
  const {
    systemInstruction,
    tools,
    toolConfig,
    safetySettings,
    cachedContent,
    ...generationConfig
  } = source;

  const body: Record<string, unknown> = {
    contents,
    generationConfig,
  };

  if (systemInstruction) {
    body.systemInstruction =
      typeof systemInstruction === "string"
        ? { parts: [{ text: systemInstruction }] }
        : systemInstruction;
  }
  if (tools) body.tools = tools;
  if (toolConfig) body.toolConfig = toolConfig;
  if (safetySettings) body.safetySettings = safetySettings;
  if (cachedContent) body.cachedContent = cachedContent;

  return body;
}

async function* streamGeminiContent(
  model: string,
  contents: unknown,
  config: unknown,
) {
  const url = new URL(
    `https://generativelanguage.googleapis.com/v1beta/models/${encodeURIComponent(
      model,
    )}:streamGenerateContent`,
  );
  url.searchParams.set("alt", "sse");

  const response = await fetch(url, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "x-goog-api-key": apiKey,
    },
    body: JSON.stringify(toGeminiRestBody(contents, config)),
  });

  if (!response.ok) {
    throw new Error(
      `Gemini stream request failed: ${response.status} ${response.statusText} ${await response.text()}`,
    );
  }

  if (!response.body) throw new Error("Gemini stream body is empty");

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  const takeEvents = () => {
    const events: string[] = [];
    let separator: RegExpMatchArray | null;

    while ((separator = buffer.match(/\r?\n\r?\n/))) {
      const boundary = separator.index ?? -1;
      if (boundary < 0) break;

      events.push(buffer.slice(0, boundary));
      buffer = buffer.slice(boundary + separator[0].length);
    }

    return events;
  };

  const parseEvent = (rawEvent: string): GeminiStreamChunk | null => {
    const data = rawEvent
      .split(/\r?\n/)
      .filter((line) => line.startsWith("data:"))
      .map((line) => line.slice(5).trimStart())
      .join("\n");

    if (!data || data === "[DONE]") return null;

    const event = JSON.parse(data) as GeminiStreamChunk;
    if (event.error) {
      throw new Error(event.error.message || "Gemini stream error");
    }

    return event;
  };

  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });
      for (const rawEvent of takeEvents()) {
        const event = parseEvent(rawEvent);
        if (event) yield event;
      }
    }

    buffer += decoder.decode();
    for (const rawEvent of takeEvents()) {
      const event = parseEvent(rawEvent);
      if (event) yield event;
    }

    if (buffer.trim()) {
      const event = parseEvent(buffer);
      if (event) yield event;
    }
  } finally {
    try {
      await reader.cancel();
    } catch {
      // The upstream connection may already be closed.
    }
    reader.releaseLock();
  }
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
      const responseStream = streamGeminiContent(model, contents, config);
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
        const streamMessage = (streamError as Error).message;
        console.warn(
          "Gemini stream ended unexpectedly; retrying without streaming:",
          streamMessage,
        );

        if (!clientClosed && !res.writableEnded) {
          try {
            const fallback = await genAI.models.generateContent({
              model,
              contents,
              config,
            });
            const parts = fallback.candidates?.[0]?.content?.parts;

            if (parts?.length) {
              send({ replace: true, parts });
              send({ done: true });
            } else {
              send({ error: "Stream interrupted" });
            }
          } catch (fallbackError) {
            console.error(
              "Gemini fallback error:",
              (fallbackError as Error).message,
            );
            send({ error: "Stream interrupted" });
          }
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
