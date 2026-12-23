"use client";

import React, { useState, useRef, useEffect } from "react";
import {
  Send,
  BookOpen,
  ShieldCheck,
  Building,
  FileText,
  AlertTriangle,
  RefreshCw,
  Cpu,
  Image as ImageIcon
} from "lucide-react";

interface Citation {
  citation_index: number;
  document_name: string;
  page_number: number;
  article_id: string;
  institution: string;
  country: string;
  ocr: boolean;
  ocr_confidence: number | null;
  ocr_warning: string | null;
}

interface Message {
  id: string;
  sender: "user" | "doca";
  text: string;
  language?: "ara" | "fra" | "eng";
  citations?: Citation[];
  warnings?: string[];
  conversation?: boolean;
  refused?: boolean;
  office?: string;
  ttft_s?: number;
  total_time_s?: number;
  tokens_per_sec?: number;
  best_score?: number;
}

interface HealthStatus {
  ready: boolean;
  ollama_available: boolean;
  ollama_model_available: boolean;
  embedding_model_available: boolean;
  source_pdf_count: number;
  vector_store_documents: number;
  issues: string[];
}

export default function DocaChatPage() {
  const [messages, setMessages] = useState<Message[]>([
    {
      id: "welcome",
      sender: "doca",
      text: "مرحباً بك في دوكا (Doca) — مساعد محلي وخاص للأنظمة الجامعية في تونس.\n\nBienvenue sur Doca — assistant local et privé pour les réglementations des universités tunisiennes.\n\nWelcome to Doca — a local, private assistant for regulations at Tunisian universities.",
      language: "fra"
    }
  ]);
  const [input, setInput] = useState("");
  const [isLoading, setIsLoading] = useState(false);
  const [activeSnippet, setActiveSnippet] = useState<{ doc: string; page: number } | null>(null);
  const [healthStatus, setHealthStatus] = useState<HealthStatus | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);

  const messagesEndRef = useRef<HTMLDivElement>(null);

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  };

  useEffect(() => {
    scrollToBottom();
  }, [messages]);

  useEffect(() => {
    let active = true;
    const readHealth = async () => {
      try {
        const response = await fetch("http://127.0.0.1:8000/api/health");
        if (!response.ok) throw new Error(`Backend returned HTTP ${response.status}`);
        const data = (await response.json()) as HealthStatus;
        if (active) {
          setHealthStatus(data);
          setHealthError(null);
        }
      } catch {
        if (active) {
          setHealthStatus(null);
          setHealthError("Doca's local API is unavailable. Start it with run_all.ps1; this status retries automatically.");
        }
      }
    };

    void readHealth();
    const intervalId = window.setInterval(readHealth, 10000);
    return () => {
      active = false;
      window.clearInterval(intervalId);
    };
  }, []);

  const handleSend = async (e?: React.FormEvent) => {
    if (e) e.preventDefault();
    const query = input.trim();
    if (!query || isLoading) return;

    const userMessage: Message = {
      id: `user-${Date.now()}`,
      sender: "user",
      text: query
    };

    const docaMessageId = `doca-${Date.now()}`;
    const initialDocaMessage: Message = {
      id: docaMessageId,
      sender: "doca",
      text: "",
      citations: [],
      warnings: []
    };

    setMessages((prev) => [...prev, userMessage, initialDocaMessage]);
    setInput("");
    setIsLoading(true);

    try {
      const response = await fetch("http://127.0.0.1:8000/api/query", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: query, stream: true })
      });

      if (!response.ok) {
        const errorBody = await response.json().catch(() => null);
        const detail = errorBody?.detail;
        throw new Error(Array.isArray(detail) ? detail.join("\n") : detail || `Backend returned HTTP ${response.status}`);
      }

      if (!response.body) {
        throw new Error("No response stream body available");
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;

        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split("\n");
        buffer = lines.pop() || "";

        for (const line of lines) {
          const trimmed = line.trim();
          if (!trimmed.startsWith("data:")) continue;

          const jsonStr = trimmed.replace(/^data:\s*/, "");
          try {
            const data = JSON.parse(jsonStr);

            if (data.event === "meta") {
              setMessages((prev) =>
                prev.map((msg) =>
                  msg.id === docaMessageId
                    ? {
                        ...msg,
                        language: data.language,
                        best_score: data.best_score,
                        citations: data.citations || [],
                        warnings: data.warnings || []
                      }
                    : msg
                )
              );
            } else if (data.event === "ttft") {
              setMessages((prev) =>
                prev.map((msg) =>
                  msg.id === docaMessageId ? { ...msg, ttft_s: data.ttft_s } : msg
                )
              );
            } else if (data.event === "token") {
              setMessages((prev) =>
                prev.map((msg) =>
                  msg.id === docaMessageId
                    ? { ...msg, text: msg.text + data.token }
                    : msg
                )
              );
            } else if (data.event === "done") {
              setMessages((prev) =>
                prev.map((msg) =>
                  msg.id === docaMessageId
                    ? {
                        ...msg,
                        refused: data.refused,
                        conversation: data.conversation,
                        office: data.office,
                        total_time_s: data.total_time_s,
                        tokens_per_sec: data.tokens_per_sec
                      }
                    : msg
                )
              );
            } else if (data.event === "error") {
              setActiveSnippet(null);
              setMessages((prev) =>
                prev.map((msg) =>
                    msg.id === docaMessageId
                      ? {
                          ...msg,
                          text: data.error || "The local request failed. Check Doca and Ollama status.",
                          citations: [],
                          warnings: [],
                          refused: false,
                          office: undefined,
                          ttft_s: undefined,
                          total_time_s: undefined,
                          tokens_per_sec: undefined
                        }
                      : msg
                )
              );
            }
          } catch {
            // Non-JSON or keep-alive ping
          }
        }
      }
    } catch (err: unknown) {
      const errorMessage =
        err instanceof TypeError
          ? "Cannot reach the local Doca API at 127.0.0.1:8000. Start the backend and retry."
          : err instanceof Error
            ? err.message
            : String(err);
      setActiveSnippet(null);
      setMessages((prev) =>
        prev.map((msg) =>
          msg.id === docaMessageId
            ? {
                ...msg,
                text: errorMessage,
                citations: [],
                warnings: [],
                refused: false,
                office: undefined,
                ttft_s: undefined,
                total_time_s: undefined,
                tokens_per_sec: undefined
              }
            : msg
        )
      );
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <div className="flex flex-col h-screen bg-slate-900 text-slate-100">
      {/* Top Navigation Bar */}
      <header className="flex items-center justify-between px-6 py-4 bg-slate-950 border-b border-slate-800">
        <div className="flex items-center space-x-3 rtl:space-x-reverse">
          <div className="w-10 h-10 rounded-xl bg-gradient-to-tr from-blue-600 to-indigo-500 flex items-center justify-center font-bold text-xl text-white shadow-lg shadow-blue-500/20">
            D
          </div>
          <div>
            <div className="flex items-center space-x-2">
              <h1 className="text-lg font-bold text-white tracking-wide">
                Doca <span className="font-arabic font-normal text-blue-400">(دوكا)</span>
              </h1>
              <span className="px-2 py-0.5 text-xs font-medium rounded-full bg-blue-500/10 text-blue-400 border border-blue-500/20">
                Universités tunisiennes
              </span>
            </div>
            <p className="text-xs text-slate-400">
              Assistant Réglementaire Universitaire Local • Universités tunisiennes
            </p>
          </div>
        </div>

        {/* Diagnostic Badges */}
        <div className="flex items-center space-x-3">
          <div className="flex items-center space-x-1.5 px-3 py-1 rounded-lg bg-emerald-500/10 border border-emerald-500/20 text-emerald-400 text-xs">
            <ShieldCheck className="w-4 h-4" />
            <span>100% Local & Privé</span>
          </div>

          <div className="flex items-center space-x-1.5 px-3 py-1 rounded-lg bg-slate-800 border border-slate-700 text-slate-300 text-xs">
            <Cpu className="w-3.5 h-3.5 text-indigo-400" />
            <span>Local Ollama</span>
          </div>
        </div>
      </header>

      <section
        role="status"
        aria-live="polite"
        className={`border-b px-6 py-3 text-sm ${
          healthStatus?.ready
            ? "border-emerald-800 bg-emerald-950 text-emerald-200"
            : "border-amber-800 bg-amber-950 text-amber-100"
        }`}
      >
        <div className="mx-auto max-w-5xl">
          <div className="flex items-center gap-2 font-semibold">
            {healthStatus?.ready ? <ShieldCheck className="h-4 w-4" /> : <AlertTriangle className="h-4 w-4" />}
            <span>{healthStatus?.ready ? "Local services ready" : "Local setup needs attention"}</span>
          </div>
          {healthError && <p className="mt-1">{healthError}</p>}
          {healthStatus && !healthStatus.ready && (
            <ul className="mt-1 list-disc space-y-1 pl-5">
              {healthStatus.issues.map((issue) => <li key={issue}>{issue}</li>)}
            </ul>
          )}
          {healthStatus && healthStatus.ready && (
            <p className="mt-1">
              {healthStatus.source_pdf_count} source PDF(s) • {healthStatus.vector_store_documents} indexed passages • local Ollama model and embeddings available
            </p>
          )}
        </div>
      </section>

      {/* Main Container: Chat + Source Inspector Drawer */}
      <div className="flex-1 flex overflow-hidden">
        {/* Messages Feed */}
        <div className="flex-1 flex flex-col justify-between overflow-y-auto p-4 md:p-6 space-y-4">
          <div className="max-w-4xl w-full mx-auto space-y-6">
            {messages.map((msg) => {
              const isArabic =
                msg.language === "ara" ||
                /[\u0600-\u06FF]/.test(msg.text.slice(0, 50));
              const isUser = msg.sender === "user";

              return (
                <div
                  key={msg.id}
                  className={`flex flex-col ${
                    isUser ? "items-end" : "items-start"
                  }`}
                >
                  <div
                    className={`max-w-3xl rounded-2xl p-5 shadow-sm ${
                      isUser
                        ? "bg-blue-600 text-white rounded-br-none"
                        : "bg-slate-800/90 text-slate-100 border border-slate-700/60 rounded-bl-none"
                    }`}
                    dir={isArabic ? "rtl" : "ltr"}
                  >
                    {/* Message Header */}
                    {!isUser && (
                      <div className="flex items-center justify-between pb-3 mb-3 border-b border-slate-700/50 text-xs text-slate-400">
                        <div className="flex items-center space-x-2">
                          <BookOpen className="w-3.5 h-3.5 text-blue-400" />
                          <span className="font-semibold text-slate-300">
                            Réponse Réglementaire Doca
                          </span>
                        </div>
                        {!msg.conversation && msg.total_time_s !== undefined && msg.total_time_s > 0 && (
                          <div className="flex items-center space-x-2 text-[11px] text-slate-400 font-mono">
                            {msg.ttft_s && <span>TTFT: {msg.ttft_s}s</span>}
                            <span>• {msg.total_time_s}s</span>
                            {msg.tokens_per_sec && (
                              <span>• {msg.tokens_per_sec} t/s</span>
                            )}
                          </div>
                        )}
                      </div>
                    )}

                    {/* Content */}
                    <div className="whitespace-pre-wrap leading-relaxed text-sm md:text-base">
                      {msg.text || (isLoading && !isUser ? (
                        <div className="flex items-center space-x-2 text-slate-400 text-sm">
                          <RefreshCw className="w-4 h-4 animate-spin text-blue-400" />
                          <span>Recherche dans les textes officiels & génération...</span>
                        </div>
                      ) : null)}
                    </div>

                    {msg.warnings && msg.warnings.length > 0 && (
                      <div className="mt-4 rounded-xl border border-amber-500/25 bg-amber-500/10 p-3 text-xs text-amber-200">
                        <div className="mb-1 flex items-center gap-2 font-semibold">
                          <AlertTriangle className="h-4 w-4 shrink-0 text-amber-400" />
                          <span>
                            {msg.language === "ara"
                              ? "تنبيه للتحقق من المصدر"
                              : msg.language === "eng"
                                ? "Source verification warning"
                                : "Avertissement : vérifier la source"}
                          </span>
                        </div>
                        <ul className="list-disc space-y-1 pl-6">
                          {msg.warnings.map((warning, index) => (
                            <li key={index}>{warning}</li>
                          ))}
                        </ul>
                      </div>
                    )}

                    {/* Administrative Referral Warning Banner (if refused) */}
                    {msg.refused && msg.office && (
                      <div className="mt-4 p-3.5 rounded-xl bg-amber-500/10 border border-amber-500/20 text-amber-300 text-xs flex items-start space-x-2.5">
                        <Building className="w-4 h-4 text-amber-400 shrink-0 mt-0.5" />
                        <div>
                          <div className="font-semibold">Orientation Administrative Officielle :</div>
                          <div>{msg.office}</div>
                        </div>
                      </div>
                    )}

                    {/* Citations Badges */}
                    {msg.citations && msg.citations.length > 0 && (
                      <div className="mt-4 pt-3 border-t border-slate-700/50">
                        <div className="text-xs font-semibold text-slate-400 mb-2 flex items-center space-x-1.5">
                          <FileText className="w-3.5 h-3.5 text-blue-400" />
                          <span>Sources & Articles Cités :</span>
                        </div>
                        <div className="flex flex-wrap gap-2">
                          {msg.citations.map((c, idx) => (
                            <button
                              key={idx}
                              onClick={() =>
                                setActiveSnippet({
                                  doc: c.document_name,
                                  page: c.page_number
                                })
                              }
                              className="group flex items-center space-x-1.5 px-2.5 py-1.5 rounded-lg bg-slate-900/80 border border-slate-700 hover:border-blue-500 text-xs text-slate-300 transition-all text-left"
                            >
                              <ImageIcon className="w-3.5 h-3.5 text-blue-400 group-hover:scale-110 transition-transform" />
                              <span className="font-medium text-slate-200">
                                {c.document_name}
                              </span>
                              <span className="text-slate-500">• P.{c.page_number}</span>
                              {c.ocr_confidence && (
                                <span
                                  className={`px-1.5 py-0.2 rounded text-[10px] font-mono ${
                                    c.ocr_confidence >= 80
                                      ? "bg-emerald-500/10 text-emerald-400"
                                      : "bg-amber-500/10 text-amber-400"
                                  }`}
                                >
                                  OCR {Math.round(c.ocr_confidence)}%
                                </span>
                              )}
                            </button>
                          ))}
                        </div>
                      </div>
                    )}
                  </div>
                </div>
              );
            })}
            <div ref={messagesEndRef} />
          </div>
        </div>

        {/* Interactive Source Inspector Panel (Flyout Modal) */}
        {activeSnippet && (
          <aside className="w-96 border-l border-slate-800 bg-slate-950 flex flex-col shadow-2xl">
            <div className="p-4 border-b border-slate-800 flex items-center justify-between">
              <div className="flex items-center space-x-2">
                <FileText className="w-4 h-4 text-blue-400" />
                <h3 className="font-semibold text-sm text-slate-200">
                  {activeSnippet.doc} (Page {activeSnippet.page})
                </h3>
              </div>
              <button
                onClick={() => setActiveSnippet(null)}
                className="text-slate-400 hover:text-white text-xs px-2 py-1 rounded bg-slate-800"
              >
                Fermer
              </button>
            </div>

            <div className="flex-1 overflow-y-auto p-4 flex flex-col items-center justify-center bg-slate-900/50">
              <img
                src={`http://127.0.0.1:8000/api/page-snippet?doc=${encodeURIComponent(
                  activeSnippet.doc
                )}&page=${activeSnippet.page}`}
                alt={`Page ${activeSnippet.page} of ${activeSnippet.doc}`}
                className="w-full rounded border border-slate-700 shadow-md object-contain"
                loading="lazy"
              />
            </div>
            <div className="p-3 bg-slate-950 border-t border-slate-800 text-[11px] text-slate-400 text-center">
              Généré à la volée par PyMuPDF (150 DPI) • Données 100% locales
            </div>
          </aside>
        )}
      </div>

      {/* Input Form */}
      <footer className="p-4 bg-slate-950 border-t border-slate-800">
        <form
          onSubmit={handleSend}
          className="max-w-4xl mx-auto flex items-center space-x-3"
        >
          <input
            type="text"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            placeholder="Posez votre question sur les réglementations universitaires (ex: ما هي تواريخ الامتحانات؟)"
            disabled={isLoading}
            className="flex-1 px-4 py-3 bg-slate-900 border border-slate-700 rounded-xl text-slate-100 placeholder-slate-500 focus:outline-none focus:ring-2 focus:ring-blue-500 focus:border-transparent text-sm md:text-base disabled:opacity-50"
          />
          <button
            type="submit"
            disabled={isLoading || !input.trim()}
            className="px-5 py-3 rounded-xl bg-blue-600 hover:bg-blue-500 text-white font-medium flex items-center space-x-2 transition-colors disabled:opacity-40 disabled:cursor-not-allowed shadow-lg shadow-blue-600/20"
          >
            {isLoading ? (
              <RefreshCw className="w-5 h-5 animate-spin" />
            ) : (
              <Send className="w-5 h-5" />
            )}
            <span className="hidden sm:inline">Envoyer</span>
          </button>
        </form>
      </footer>
    </div>
  );
}
