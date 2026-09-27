/**
 * Edit this file to point the demo at your deployed API, then commit.
 * GitHub Actions republishes the site on every push to the default branch.
 *
 * A read-only demo backend needs no API key here: the key is only required for
 * ingest/admin endpoints, which a read-only deployment does not expose.
 */
window.BI_RAG_CONFIG = {
  // Origin of the deployed FastAPI service. No trailing /api/v1 needed.
  apiBase: "https://bi-rag-api.onrender.com",

  // Optional shared token. Leave empty for a read-only demo. Never commit a
  // write-capable key to a public repository.
  apiKey: "",

  // Shown in the "try one of these" chips. Edit freely.
  examples: [
    "Which EMEA customers have the highest refund rate?",
    "What caused the Q3 EMEA revenue decline?",
    "How is net revenue retention computed?",
    "Summarise the refund policy timeline.",
    "What is the data pipeline certification requirement?",
    "What happens if I ask about something you do not know?",
  ],
};
