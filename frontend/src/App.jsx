import { useEffect, useState } from "react";
import {
  ResponsiveContainer,
  AreaChart,
  Area,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
} from "recharts";

const API_URL = "http://127.0.0.1:8000";

export default function App() {
  const [etfs, setEtfs] = useState([]);
  const [metrics, setMetrics] = useState([]);
  const [simForm, setSimForm] = useState({
    initial_amount: 1000,
    monthly_contribution: 200,
    annual_rate_pct: 7,
    years: 20,
  });
  const [simResult, setSimResult] = useState(null);
  const [error, setError] = useState("");

  useEffect(() => {
    Promise.all([
      fetch(`${API_URL}/etfs`).then((r) => r.json()),
      fetch(`${API_URL}/ml/metrics`).then((r) => r.json()),
    ])
      .then(([etfData, mlData]) => {
        setEtfs(etfData.items || []);
        setMetrics(mlData.items || []);
      })
      .catch(() => setError("No se pudo conectar con la API de INVESTIA en :8000."));
  }, []);

  const handleSimulate = async (e) => {
    e.preventDefault();
    setError("");
    const res = await fetch(`${API_URL}/retirement/simulate`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(simForm),
    });
    if (!res.ok) {
      setError("Error al ejecutar la simulación.");
      return;
    }
    setSimResult(await res.json());
  };

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 p-6 space-y-8">
      <header className="max-w-6xl mx-auto border-b border-slate-800 pb-4">
        <h1 className="text-2xl font-bold tracking-tight">INVESTIA — US ETFs MVP</h1>
        <p className="text-sm text-slate-400">
          Caché EOD en PostgreSQL, modelos ML offline y simulador matemático educativo.
        </p>
      </header>

      {error && (
        <div className="max-w-6xl mx-auto rounded bg-red-950 border border-red-700 p-3 text-sm text-red-200">
          {error}
        </div>
      )}

      <main className="max-w-6xl mx-auto space-y-8">
        <section className="grid grid-cols-1 md:grid-cols-3 gap-4">
          {metrics.map((m) => (
            <div key={m.id} className="rounded-xl bg-slate-900 border border-slate-800 p-4">
              <div className="text-xs uppercase text-slate-400">{m.model_type}</div>
              <div className="text-lg font-semibold mt-1">{m.target_variable}</div>
              <div className="text-2xl font-bold text-emerald-400 mt-2">
                {m.metric_name}: {Number(m.metric_value).toFixed(4)}
              </div>
              <div className="text-xs text-slate-500 mt-1">Corte: {m.as_of_date}</div>
            </div>
          ))}
        </section>

        <section className="rounded-xl bg-slate-900 border border-slate-800 p-4 overflow-x-auto">
          <h2 className="text-lg font-semibold mb-3">Universo de ETFs ({etfs.length})</h2>
          <table className="w-full text-sm text-left">
            <thead className="text-slate-400 border-b border-slate-800">
              <tr>
                <th className="py-2 pr-4">Ticker</th>
                <th className="py-2 pr-4">Nombre</th>
                <th className="py-2 pr-4">Categoría</th>
                <th className="py-2 pr-4">Último cierre</th>
                <th className="py-2">Fecha</th>
              </tr>
            </thead>
            <tbody>
              {etfs.map((etf) => (
                <tr key={etf.ticker} className="border-b border-slate-900">
                  <td className="py-2 pr-4 font-mono font-semibold">{etf.ticker}</td>
                  <td className="py-2 pr-4">{etf.name}</td>
                  <td className="py-2 pr-4 text-slate-300">{etf.category}</td>
                  <td className="py-2 pr-4">${Number(etf.last_close).toFixed(2)}</td>
                  <td className="py-2 text-slate-400">{etf.last_date}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </section>

        <section className="rounded-xl bg-slate-900 border border-slate-800 p-4 space-y-4">
          <h2 className="text-lg font-semibold">Simulador de retiro (educativo)</h2>
          <form onSubmit={handleSimulate} className="grid grid-cols-2 md:grid-cols-5 gap-3">
            <input
              type="number"
              className="rounded bg-slate-950 border border-slate-700 px-3 py-2 text-sm"
              value={simForm.initial_amount}
              onChange={(e) => setSimForm({ ...simForm, initial_amount: Number(e.target.value) })}
              placeholder="Monto inicial"
            />
            <input
              type="number"
              className="rounded bg-slate-950 border border-slate-700 px-3 py-2 text-sm"
              value={simForm.monthly_contribution}
              onChange={(e) => setSimForm({ ...simForm, monthly_contribution: Number(e.target.value) })}
              placeholder="Aporte mensual"
            />
            <input
              type="number"
              step="0.5"
              className="rounded bg-slate-950 border border-slate-700 px-3 py-2 text-sm"
              value={simForm.annual_rate_pct}
              onChange={(e) => setSimForm({ ...simForm, annual_rate_pct: Number(e.target.value) })}
              placeholder="Tasa anual %"
            />
            <input
              type="number"
              className="rounded bg-slate-950 border border-slate-700 px-3 py-2 text-sm"
              value={simForm.years}
              onChange={(e) => setSimForm({ ...simForm, years: Number(e.target.value) })}
              placeholder="Años"
            />
            <button
              type="submit"
              className="rounded bg-emerald-500 hover:bg-emerald-400 text-slate-950 font-semibold px-4 py-2 text-sm"
            >
              Simular
            </button>
          </form>

          {simResult && (
            <div className="space-y-4 pt-2">
              <div className="flex flex-wrap gap-6 text-sm">
                <span>Aportado: <strong>${simResult.total_contributed.toLocaleString()}</strong></span>
                <span>Crecimiento estimado: <strong>${simResult.estimated_growth.toLocaleString()}</strong></span>
                <span className="text-emerald-400">Saldo final: <strong>${simResult.final_balance.toLocaleString()}</strong></span>
              </div>

              <div className="h-72 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <AreaChart data={simResult.projection}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis dataKey="year" stroke="#94a3b8" />
                    <YAxis stroke="#94a3b8" tickFormatter={(v) => `$${(v / 1000).toFixed(0)}k`} />
                    <Tooltip
                      contentStyle={{ backgroundColor: "#0f172a", borderColor: "#334155" }}
                      formatter={(value) => `$${Number(value).toLocaleString()}`}
                    />
                    <Legend />
                    <Area
                      type="monotone"
                      dataKey="contributed"
                      stackId="1"
                      stroke="#38bdf8"
                      fill="#0284c7"
                      fillOpacity={0.35}
                      name="Aportado"
                    />
                    <Area
                      type="monotone"
                      dataKey="estimated_growth"
                      stackId="1"
                      stroke="#34d399"
                      fill="#10b981"
                      fillOpacity={0.45}
                      name="Crecimiento estimado"
                    />
                  </AreaChart>
                </ResponsiveContainer>
              </div>

              <p className="text-xs text-slate-400">{simResult.disclaimer}</p>
            </div>
          )}
        </section>
      </main>
    </div>
  );
}
