import "dotenv/config";
import { Pinecone } from "@pinecone-database/pinecone";
import express from "express";
import { PDFParse } from "pdf-parse";
import { RecursiveCharacterTextSplitter } from "@langchain/textsplitters";
import { MistralAIEmbeddings } from "@langchain/mistralai";
import fs from "fs";

const app = express();

const parsePdf = async () => {
  const pc = new Pinecone({ apiKey: process.env.PINECONE_API_KEY });
  const index = pc.Index("cohort-rag");

  const embeddings = new MistralAIEmbeddings({
    apiKey: process.env.MISTRAL_API_KEY,
    model: "mistral-embed",
  });
  // Read the PDF
  let dataBuffer = fs.readFileSync("./student_journey.pdf");
  const parser = new PDFParse({
    data: dataBuffer,
  });
  const data = await parser.getText();

  // Split the PDF text into chunks
  const splitter = new RecursiveCharacterTextSplitter({
    chunkSize: 500,
    chunkOverlap: 0,
  });

  const chunks = await splitter.splitText(data.text);

  // console.log(chunks);
  const docs = await Promise.all(
    chunks.map(async (chunk) => {
      const embedding = await embeddings.embedQuery(chunk);
      return {
        text: chunk,
        embedding,
      };
    }),
  );
  console.log(docs);
  const result = await index.upsert({
    records: docs.map((doc, i) => ({
      id: `doc-${i}`,
      values: doc.embedding,
      metadata: {
        text: doc.text,
      },
    })),
  });
  const embd = await embeddings.embedQuery("how was the internship ?");
  console.log(embd);

  const pinecoeResult = await index.query({
    vector: embd,
    topK: 2,
  });
  console.log(pinecoeResult);
};

parsePdf();

app.listen(3000, () => {
  console.log("server running at port 3000");
});
