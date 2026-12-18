import { BrowserRouter, Routes, Route, NavLink } from "react-router-dom";
import "./styles/global.css";
import Home from "./pages/Home";
import ByMovie from "./pages/ByMovie";
import ByMood from "./pages/ByMood";
import ByMovieAndMood from "./pages/ByMovieAndMood";
import Personalized from "./pages/Personalized";
import Hybrid from "./pages/Hybrid";
import About from "./pages/About";

const NAV = [
  { to: "/by-movie",         label: "By Movie" },
  { to: "/by-mood",          label: "By Mood" },
  { to: "/by-movie-and-mood",label: "Movie+Mood" },
  { to: "/personalized",     label: "Personalized" },
  { to: "/hybrid",           label: "Hybrid" },
  { to: "/about",            label: "About" },
];

export default function App() {
  return (
    <BrowserRouter>
      <div className="app-shell">
        <nav className="nav">
          <NavLink to="/" className="nav-logo" style={{ textDecoration: "none" }}>
            🎬 MovieMatch
          </NavLink>
          <ul className="nav-links">
            {NAV.map(({ to, label }) => (
              <li key={to}>
                <NavLink
                  to={to}
                  className={({ isActive }) => isActive ? "active" : undefined}
                >
                  {label}
                </NavLink>
              </li>
            ))}
          </ul>
        </nav>
        <Routes>
          <Route path="/" element={<Home />} />
          <Route path="/by-movie" element={<ByMovie />} />
          <Route path="/by-mood" element={<ByMood />} />
          <Route path="/by-movie-and-mood" element={<ByMovieAndMood />} />
          <Route path="/personalized" element={<Personalized />} />
          <Route path="/hybrid" element={<Hybrid />} />
          <Route path="/about" element={<About />} />
        </Routes>
      </div>
    </BrowserRouter>
  );
}
