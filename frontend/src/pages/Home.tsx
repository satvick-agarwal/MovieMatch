// Home — landing page with mode selector
import { Link } from "react-router-dom";

const MODES = [
  {
    path: "/by-movie",
    emoji: "🎬",
    title: "By Movie",
    desc: "Pick a movie you love — get similar recommendations based on content.",
  },
  {
    path: "/by-mood",
    emoji: "🎭",
    title: "By Mood",
    desc: "Describe what you're in the mood for — we'll find the right film.",
  },
  {
    path: "/by-movie-and-mood",
    emoji: "✨",
    title: "Movie + Mood",
    desc: "Combine a reference film with a mood or theme for precision picks.",
  },
  {
    path: "/personalized",
    emoji: "🧠",
    title: "Personalized",
    desc: "Rate a few movies and get neural collaborative-filtering recommendations.",
  },
  {
    path: "/hybrid",
    emoji: "🔀",
    title: "Hybrid",
    desc: "All signals at once: your ratings, a reference film, and a mood query.",
  },
];

export default function Home() {
  return (
    <main className="page">
      <h1 className="page-title">MovieMatch</h1>
      <p className="page-subtitle">
        A neural hybrid movie recommender — trained on MovieLens, powered by your taste.
      </p>
      <div
        style={{
          display: "grid",
          gridTemplateColumns: "repeat(auto-fill, minmax(220px, 1fr))",
          gap: "1.2rem",
          marginTop: "1.5rem",
        }}
      >
        {MODES.map((m) => (
          <Link
            key={m.path}
            to={m.path}
            style={{ textDecoration: "none" }}
          >
            <div
              style={{
                background: "var(--bg-card)",
                border: "1px solid var(--border)",
                borderRadius: "var(--radius-lg)",
                padding: "1.5rem",
                height: "100%",
                transition: "border-color 0.2s, transform 0.2s",
                cursor: "pointer",
              }}
              onMouseEnter={(e) => {
                (e.currentTarget as HTMLDivElement).style.borderColor = "var(--accent)";
                (e.currentTarget as HTMLDivElement).style.transform = "translateY(-2px)";
              }}
              onMouseLeave={(e) => {
                (e.currentTarget as HTMLDivElement).style.borderColor = "var(--border)";
                (e.currentTarget as HTMLDivElement).style.transform = "";
              }}
            >
              <div style={{ fontSize: "2.2rem", marginBottom: "0.75rem" }}>{m.emoji}</div>
              <div style={{ fontWeight: 700, marginBottom: "0.4rem", fontSize: "1.05rem" }}>
                {m.title}
              </div>
              <div style={{ fontSize: "0.85rem", color: "var(--text-muted)", lineHeight: 1.5 }}>
                {m.desc}
              </div>
            </div>
          </Link>
        ))}
      </div>
      <p
        style={{
          marginTop: "3rem",
          fontSize: "0.8rem",
          color: "var(--text-dim)",
          textAlign: "center",
        }}
      >
        Trained on MovieLens ml-latest-small · 5,069 mapped films · MF model (HR@10 = 0.696 on Split A)
      </p>
    </main>
  );
}
