import { useEffect, useMemo, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { isAxiosError } from "axios";
import {
  FiSend,
  FiAlertCircle,
  FiMic,
  FiSquare,
  FiFileText,
  FiBookOpen,
  FiChevronDown,
  FiExternalLink,
} from "react-icons/fi";

import { MessageBubble } from "./components/MessageBubble";
import { PetitionDraftWorkspace } from "./components/PetitionDraftWorkspace";
import { Sidebar } from "./components/Sidebar";
import {
  postChatStreamOrFallback,
  postPetitionDraft,
  resetChat,
} from "./services/api";
import type {
  Citation,
  DocTypeFilter,
  PetitionDraftResponse,
  ProgressStep,
  UIMessage,
} from "./types/chat";

const CHAT_THINKING_STAGE_ORDER = [
  "understanding",
  "retrieval",
  "drafting",
  "voice",
] as const;
const PETITION_THINKING_STAGE_ORDER = [
  "understanding",
  "retrieval",
  "drafting",
] as const;

const CHAT_THINKING_STAGE_LABELS: Record<
  (typeof CHAT_THINKING_STAGE_ORDER)[number],
  string
> = {
  understanding: "Planning & Decomposition",
  retrieval: "Deep Retrieval & Synthesis",
  drafting: "Answer Drafting",
  voice: "Safety & Precision Check",
};

const PETITION_THINKING_STAGE_LABELS: Record<
  (typeof PETITION_THINKING_STAGE_ORDER)[number],
  string
> = {
  understanding: "Extracting Petition Intent",
  retrieval: "Retrieving Bare Act Sections",
  drafting: "Drafting Structured Petition",
};

function createInitialThinkingSteps(mode: "chat" | "petition"): ProgressStep[] {
  if (mode === "petition") {
    return PETITION_THINKING_STAGE_ORDER.map((stage, index) => ({
      stage,
      label: PETITION_THINKING_STAGE_LABELS[stage],
      status: index === 0 ? "active" : "pending",
    }));
  }

  return CHAT_THINKING_STAGE_ORDER.map((stage, index) => ({
    stage,
    label: CHAT_THINKING_STAGE_LABELS[stage],
    status: index === 0 ? "active" : "pending",
  }));
}

function getStatusRank(status: ProgressStep["status"]): number {
  if (status === "done") return 2;
  if (status === "active") return 1;
  return 0;
}

type BrowserSpeechRecognition = {
  continuous: boolean;
  interimResults: boolean;
  lang: string;
  start: () => void;
  stop: () => void;
  onresult: ((event: SpeechRecognitionEvent) => void) | null;
  onerror: ((event: SpeechRecognitionErrorEvent) => void) | null;
  onend: (() => void) | null;
};

type SpeechRecognitionEvent = {
  resultIndex: number;
  results: ArrayLike<{
    isFinal: boolean;
    0: {
      transcript: string;
      confidence?: number;
    };
  }>;
};

type SpeechRecognitionErrorEvent = {
  error: string;
};

type SpeechRecognitionConstructor = new () => BrowserSpeechRecognition;

function resolveAutoSpeechSeedLang(): "hi-IN" | "en-IN" {
  const browserLanguages =
    typeof navigator !== "undefined"
      ? [...(navigator.languages ?? []), navigator.language ?? ""]
      : [];
  const hasHindiLocale = browserLanguages.some((lang) =>
    lang.toLowerCase().startsWith("hi"),
  );
  return hasHindiLocale ? "hi-IN" : "en-IN";
}

function resolveSpeechLangFromHint(
  languageHint: string | null,
): "hi-IN" | "en-IN" {
  const hint = (languageHint ?? "").toLowerCase();
  if (!hint) {
    return resolveAutoSpeechSeedLang();
  }

  if (hint.includes("hindi") || hint === "hi" || hint.startsWith("hi-")) {
    return "hi-IN";
  }

  if (
    hint.includes("english") ||
    hint === "en" ||
    hint.startsWith("en-") ||
    hint.includes("hinglish") ||
    hint.includes("both")
  ) {
    return "en-IN";
  }

  return "en-IN";
}

function toLanguageHintValue(
  lang: "hi-IN" | "en-IN" | null,
): "hi" | "en" | null {
  if (!lang) return null;
  return lang.startsWith("hi") ? "hi" : "en";
}

function detectDominantSpeechLang(text: string): "hi-IN" | "en-IN" | null {
  const devanagariCount = (text.match(/[\u0900-\u097F]/g) ?? []).length;
  const latinCount = (text.match(/[A-Za-z]/g) ?? []).length;
  const totalLetters = devanagariCount + latinCount;

  if (devanagariCount === 0 && latinCount === 0) {
    return null;
  }

  // Avoid flipping language on tiny/noisy fragments.
  if (totalLetters < 6) {
    return null;
  }

  if (devanagariCount >= latinCount * 1.4) {
    return "hi-IN";
  }

  if (latinCount >= devanagariCount * 1.4) {
    return "en-IN";
  }

  return null;
}

function inferLanguageHintFromText(text: string): "hi" | "en" | null {
  const detected = detectDominantSpeechLang(text);
  if (!detected) return null;
  return detected.startsWith("hi") ? "hi" : "en";
}

function normalizeTranscriptForInput(text: string): string {
  return text
    .replace(/\s+/g, " ")
    .replace(/\s+([,.!?;:])/g, "$1")
    .replace(/\s+([।])/g, "$1")
    .replace(/([([{])\s+/g, "$1")
    .replace(/\s+([)\]}])/g, "$1")
    .trimStart();
}

function createSessionId(): string {
  return crypto.randomUUID();
}

function formatDurationClock(totalSeconds: number): string {
  const safe = Math.max(0, Math.floor(totalSeconds));
  const hours = Math.floor(safe / 3600);
  const minutes = Math.floor((safe % 3600) / 60);
  const seconds = safe % 60;

  if (hours > 0) {
    return `${hours.toString().padStart(2, "0")}:${minutes
      .toString()
      .padStart(2, "0")}:${seconds.toString().padStart(2, "0")}`;
  }

  return `${minutes.toString().padStart(2, "0")}:${seconds
    .toString()
    .padStart(2, "0")}`;
}

function toTitleCase(value: string): string {
  return value
    .replace(/[_-]+/g, " ")
    .replace(/\s+/g, " ")
    .trim()
    .split(" ")
    .map((word) =>
      word.length > 0
        ? `${word.charAt(0).toUpperCase()}${word.slice(1).toLowerCase()}`
        : word,
    )
    .join(" ");
}

function App() {
  const AUTO_SEND_SILENCE_MS = 1300;
  const apiBase = import.meta.env.VITE_API_BASE_URL ?? "http://localhost:8000";
  const voiceEnabled =
    (import.meta.env.VITE_ENABLE_VOICE_CHAT ?? "true").toString() !== "false";
  const [sessionId, setSessionId] = useState<string>(createSessionId);
  const [messages, setMessages] = useState<UIMessage[]>([]);
  const [query, setQuery] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [activeMode, setActiveMode] = useState<"chat" | "petition">("chat");
  const [filter, setFilter] = useState<DocTypeFilter>(null);
  const [languageHint, setLanguageHint] = useState<string | null>(null);
  const [isRecording, setIsRecording] = useState(false);
  const [recordingSeconds, setRecordingSeconds] = useState(0);
  const recordingTimerRef = useRef<number | null>(null);
  const autoSendTimeoutRef = useRef<number | null>(null);
  const recognitionRef = useRef<BrowserSpeechRecognition | null>(null);
  const latestQueryRef = useRef("");
  const transcriptFinalRef = useRef("");
  const shouldAutoSendRef = useRef(false);
  const speechLangRef = useRef<"hi-IN" | "en-IN">("en-IN");
  const messagesEndRef = useRef<HTMLDivElement>(null);
  const queryInputRef = useRef<HTMLTextAreaElement>(null);
  const composerDockRef = useRef<HTMLDivElement>(null);
  const [sourceModal, setSourceModal] = useState<{
    open: boolean;
    messageId: string | null;
    citations: Citation[];
  }>({
    open: false,
    messageId: null,
    citations: [],
  });
  const [expandedSourceIndexes, setExpandedSourceIndexes] = useState<number[]>(
    [],
  );
  const [pdfViewer, setPdfViewer] = useState<{
    open: boolean;
    url: string;
    title: string;
  }>({
    open: false,
    url: "",
    title: "",
  });

  const petitionTestPrompts = [
    {
      title: "Writ Against License Cancellation",
      subtitle: "Constitutional Remedy",
      prompt:
        "Draft a writ petition under Article 226 before the High Court challenging cancellation of my municipal trade license dated 18.03.2026. I run a medicine wholesale shop in Jaipur for 9 years and had valid renewal till 31.12.2026. The license was cancelled without show-cause notice or hearing, citing vague public complaints. I filed representations dated 20.03.2026 and 27.03.2026, but no response came. Because of cancellation, stock movement and GST billing are blocked, causing daily business loss. Petitioner is Rajesh Sharma (proprietor) and respondents are Municipal Commissioner and Licensing Officer. Reliefs sought: quash cancellation order, direct restoration of license, restrain coercive action, and grant any other suitable relief with costs.",
    },
    {
      title: "Eviction + Rent Arrears",
      subtitle: "Civil Litigation",
      prompt:
        "Draft a civil eviction petition for landlord under applicable rent law for a commercial shop at Laxmi Market, Delhi. Petitioner is owner Meera Khanna and respondent is tenant Aman Retail LLP. Rent agreed was Rs. 75,000 per month under lease deed dated 01.04.2022 for 5 years. Tenant defaulted from August 2025 to March 2026 and has not paid electricity and CAM charges despite repeated reminders. Legal notice dated 05.02.2026 demanded arrears and termination on persistent default, but tenant neither replied nor vacated. Petitioner requires premises for bona fide expansion of family business. Reliefs sought: eviction decree, recovery of rent arrears with interest, mesne profits till vacant possession, and litigation costs.",
    },
    {
      title: "Service Termination Challenge",
      subtitle: "Administrative Law",
      prompt:
        "Draft a petition challenging termination from government contractual service on grounds of violation of natural justice. Petitioner Priya Nair was appointed as contractual data analyst in State Health Mission on 01.07.2023 with yearly renewals and excellent appraisals. Termination order dated 22.02.2026 states unsatisfactory performance but no prior memo, inquiry, or hearing was given. Petitioner had submitted leave records and project completion reports showing targets met. The termination was allegedly retaliatory after she raised procurement irregularity complaints in January 2026. Respondents are State Health Mission Director and HR Officer. Reliefs sought: set aside termination order, reinstate with continuity, release withheld dues, and protect petitioner from victimization.",
    },
  ];

  const scrollToBottom = () => {
    if (messagesEndRef.current) {
      messagesEndRef.current.scrollIntoView({
        behavior: "smooth",
        block: "end",
      });
    }
  };

  const resizeQueryInput = () => {
    const el = queryInputRef.current;
    if (!el) return;

    const maxHeight = 170;
    el.style.height = "auto";
    const nextHeight = Math.min(el.scrollHeight, maxHeight);
    el.style.height = `${nextHeight}px`;
    el.style.overflowY = el.scrollHeight > maxHeight ? "auto" : "hidden";
  };

  const upsertThinkingStep = (
    existing: ProgressStep[] | undefined,
    incoming: { stage: string; label: string; status: "active" | "done" },
  ): ProgressStep[] => {
    const base =
      existing && existing.length > 0
        ? [...existing]
        : createInitialThinkingSteps(activeMode);

    const normalized = incoming.stage.toLowerCase();
    const stageIndex = base.findIndex((s) => s.stage === normalized);
    if (stageIndex === -1) {
      return base;
    }

    const current = base[stageIndex];
    const nextStatus =
      getStatusRank(incoming.status) >= getStatusRank(current.status)
        ? incoming.status
        : current.status;

    base[stageIndex] = {
      ...current,
      label: incoming.label || current.label,
      status: nextStatus,
    };

    // Keep progress visually linear: after a stage is done, ensure the next stage is at least active.
    if (base[stageIndex].status === "done" && stageIndex < base.length - 1) {
      const next = base[stageIndex + 1];
      if (next.status === "pending") {
        base[stageIndex + 1] = {
          ...next,
          status: "active",
        };
      }
    }

    return base;
  };

  const runPetitionProgressAnimation = async (
    assistantId: string,
  ): Promise<void> => {
    const stageFlow = [
      {
        stage: "understanding",
        label: PETITION_THINKING_STAGE_LABELS.understanding,
        status: "done" as const,
      },
      {
        stage: "retrieval",
        label: PETITION_THINKING_STAGE_LABELS.retrieval,
        status: "done" as const,
      },
      {
        stage: "drafting",
        label: PETITION_THINKING_STAGE_LABELS.drafting,
        status: "active" as const,
      },
    ];

    for (const step of stageFlow) {
      await new Promise((resolve) => window.setTimeout(resolve, 260));
      setMessages((prev) =>
        prev.map((message) =>
          message.id === assistantId
            ? {
                ...message,
                thinkingSteps: upsertThinkingStep(message.thinkingSteps, step),
              }
            : message,
        ),
      );
    }
  };

  const handleOpenSources = (messageId: string, citations: Citation[]) => {
    setSourceModal({
      open: true,
      messageId,
      citations,
    });
    setExpandedSourceIndexes(citations.length > 0 ? [0] : []);
  };

  const handleCloseSources = () => {
    setSourceModal({
      open: false,
      messageId: null,
      citations: [],
    });
    setExpandedSourceIndexes([]);
  };

  const toggleSourceAccordion = (index: number) => {
    setExpandedSourceIndexes((prev) =>
      prev.includes(index)
        ? prev.filter((item) => item !== index)
        : [...prev, index],
    );
  };

  const openCitationPdf = (citation: Citation) => {
    const sourceFile = citation.source_file?.trim();
    if (!sourceFile) return;

    const looksLikeUrl = /^https?:\/\//i.test(sourceFile);
    const targetUrl = looksLikeUrl
      ? sourceFile
      : `${apiBase}/documents/open?source_file=${encodeURIComponent(sourceFile)}`;
    const sourceName = sourceFile.split(/[\\/]/).pop() || sourceFile;
    const formattedFileName = toTitleCase(sourceName.replace(/\.pdf$/i, ""));

    setPdfViewer({
      open: true,
      url: targetUrl,
      title: `${formattedFileName}.pdf`,
    });
  };

  const closePdfViewer = () => {
    setPdfViewer({
      open: false,
      url: "",
      title: "",
    });
  };

  useEffect(() => {
    scrollToBottom();
  }, [messages, loading]);

  useEffect(() => {
    resizeQueryInput();
  }, [query]);

  useEffect(() => {
    latestQueryRef.current = query;
  }, [query]);

  useEffect(() => {
    if (activeMode === "petition" && filter !== "bare_act") {
      setFilter("bare_act");
    }
  }, [activeMode, filter]);

  useEffect(() => {
    const el = composerDockRef.current;
    if (!el) return;

    const updatePadding = () => {
      if (messagesEndRef.current) {
        messagesEndRef.current.style.height = `${el.offsetHeight + 40}px`;
      }
    };

    updatePadding();

    const observer = new ResizeObserver(updatePadding);
    observer.observe(el);
    window.addEventListener("resize", updatePadding);

    return () => {
      observer.disconnect();
      window.removeEventListener("resize", updatePadding);
    };
  }, []);

  useEffect(() => {
    return () => {
      if (recordingTimerRef.current !== null) {
        window.clearInterval(recordingTimerRef.current);
      }
      if (autoSendTimeoutRef.current !== null) {
        window.clearTimeout(autoSendTimeoutRef.current);
      }
      recognitionRef.current?.stop();
    };
  }, []);

  const clearAutoSendTimer = () => {
    if (autoSendTimeoutRef.current !== null) {
      window.clearTimeout(autoSendTimeoutRef.current);
      autoSendTimeoutRef.current = null;
    }
  };

  const stopVoiceCapture = (autoSend: boolean) => {
    shouldAutoSendRef.current = autoSend;
    clearAutoSendTimer();
    recognitionRef.current?.stop();
    recognitionRef.current = null;
    setIsRecording(false);

    if (recordingTimerRef.current !== null) {
      window.clearInterval(recordingTimerRef.current);
      recordingTimerRef.current = null;
    }
    setRecordingSeconds(0);
  };

  const queueAutoSendOnPause = () => {
    clearAutoSendTimer();
    autoSendTimeoutRef.current = window.setTimeout(() => {
      stopVoiceCapture(true);
    }, AUTO_SEND_SILENCE_MS);
  };

  const handleSend = async (
    messageText?: string,
    detectedLanguageHint?: "hi" | "en" | null,
  ) => {
    const textToSend = messageText || query;
    const trimmed = textToSend.trim();
    if (!trimmed || loading) {
      return;
    }

    const effectiveLanguageHint =
      detectedLanguageHint ??
      languageHint ??
      inferLanguageHintFromText(trimmed);

    const userMessage: UIMessage = {
      id: `${Date.now()}-user`,
      role: "user",
      content: trimmed,
      createdAt: new Date().toISOString(),
    };

    setMessages((prev) => [...prev, userMessage]);
    if (!messageText) setQuery("");
    setLoading(true);
    setError(null);

    const assistantId = `${Date.now()}-assistant`;
    const assistantPlaceholder: UIMessage = {
      id: assistantId,
      role: "assistant",
      content: "",
      createdAt: new Date().toISOString(),
      isStreaming: true,
      thinkingSteps: createInitialThinkingSteps(activeMode),
    };
    setMessages((prev) => [...prev, assistantPlaceholder]);

    try {
      if (activeMode === "petition") {
        await runPetitionProgressAnimation(assistantId);
        const response: PetitionDraftResponse = await postPetitionDraft({
          user_query: trimmed,
          session_id: sessionId,
          doc_type_filter: filter,
          language_hint: effectiveLanguageHint,
        });

        setMessages((prev) =>
          prev.map((message) =>
            message.id === assistantId
              ? {
                  ...message,
                  content: response.full_text,
                  petitionDraft: response,
                  citations: response.citations,
                  isStreaming: false,
                  thinkingSteps: undefined,
                  isGeneratingAudio: false,
                }
              : message,
          ),
        );
      } else {
        const response = await postChatStreamOrFallback(
          {
            query: trimmed,
            session_id: sessionId,
            doc_type_filter: filter,
            language_hint: effectiveLanguageHint,
          },
          (delta) => {
            setMessages((prev) =>
              prev.map((message) =>
                message.id === assistantId
                  ? {
                      ...message,
                      content: `${message.content}${delta}`,
                    }
                  : message,
              ),
            );
          },
          (progress) => {
            setMessages((prev) =>
              prev.map((message) =>
                message.id === assistantId
                  ? {
                      ...message,
                      thinkingSteps: upsertThinkingStep(
                        message.thinkingSteps,
                        progress,
                      ),
                    }
                  : message,
              ),
            );
          },
        );

        const audioDataUrl = response.audio_base64
          ? `data:${response.audio_mime_type || "audio/mpeg"};base64,${response.audio_base64}`
          : undefined;

        setMessages((prev) =>
          prev.map((message) =>
            message.id === assistantId
              ? {
                  ...message,
                  content: response.answer,
                  citations: response.citations,
                  isStreaming: false,
                  thinkingSteps: undefined,
                  isGeneratingAudio: false,
                  audioDataUrl,
                  audioError: response.audio_error ?? null,
                }
              : message,
          ),
        );
      }
    } catch (err) {
      setMessages((prev) =>
        prev.filter((message) => message.id !== assistantId),
      );
      if (isAxiosError(err) && err.code === "ECONNABORTED") {
        setError(
          "Draft is taking longer than expected. The backend is still processing. Please wait a bit and retry.",
        );
      } else {
        setError("Unable to reach backend or process response. Please retry.");
      }
      console.error(err);
    } finally {
      setLoading(false);
    }
  };

  const handleReset = async () => {
    try {
      await resetChat(sessionId);
    } catch (err) {
      console.error(err);
    }
    setMessages([]);
    setQuery("");
    setError(null);
    setSessionId(createSessionId());
  };

  const handleVoiceRecordToggle = async () => {
    if (loading || !voiceEnabled) {
      return;
    }

    if (isRecording) {
      stopVoiceCapture(false);
      return;
    }

    try {
      const speechGlobal = window as typeof window & {
        SpeechRecognition?: SpeechRecognitionConstructor;
        webkitSpeechRecognition?: SpeechRecognitionConstructor;
      };
      const RecognitionCtor =
        speechGlobal.SpeechRecognition || speechGlobal.webkitSpeechRecognition;

      if (!RecognitionCtor) {
        setError(
          "Speech recognition is not supported in this browser. Please use text input.",
        );
        return;
      }

      const recognition = new RecognitionCtor();
      recognition.continuous = true;
      recognition.interimResults = true;
      const initialSpeechLang = resolveSpeechLangFromHint(languageHint);
      recognition.lang = initialSpeechLang;
      speechLangRef.current = initialSpeechLang;

      transcriptFinalRef.current = query.trim() ? `${query.trim()} ` : "";
      recognitionRef.current = recognition;

      recognition.onresult = (event: SpeechRecognitionEvent) => {
        let interimSegment = "";
        for (
          let idx = event.resultIndex;
          idx < event.results.length;
          idx += 1
        ) {
          const result = event.results[idx];
          const spokenPart = result[0]?.transcript ?? "";
          if (result.isFinal) {
            transcriptFinalRef.current = `${transcriptFinalRef.current}${spokenPart}`;
          } else {
            interimSegment += spokenPart;
          }
        }

        const nextQuery = normalizeTranscriptForInput(
          `${transcriptFinalRef.current}${interimSegment}`,
        );
        setQuery(nextQuery);

        queueAutoSendOnPause();
      };

      recognition.onerror = (event: SpeechRecognitionErrorEvent) => {
        stopVoiceCapture(false);
        if (event.error !== "aborted") {
          setError("Voice transcription failed. Please retry.");
        }
      };

      recognition.onend = () => {
        clearAutoSendTimer();
        setIsRecording(false);
        if (recordingTimerRef.current !== null) {
          window.clearInterval(recordingTimerRef.current);
          recordingTimerRef.current = null;
        }
        setRecordingSeconds(0);

        const shouldAutoSend = shouldAutoSendRef.current;
        shouldAutoSendRef.current = false;
        recognitionRef.current = null;

        const candidate =
          latestQueryRef.current.trim() || transcriptFinalRef.current.trim();
        if (shouldAutoSend && candidate && !loading) {
          setQuery("");
          const autoDetected = inferLanguageHintFromText(candidate);
          void handleSend(
            candidate,
            languageHint
              ? toLanguageHintValue(speechLangRef.current)
              : autoDetected,
          );
        }
      };

      recognition.start();
      setError(null);
      setIsRecording(true);
      setRecordingSeconds(0);
      recordingTimerRef.current = window.setInterval(() => {
        setRecordingSeconds((prev) => prev + 1);
      }, 1000);
    } catch (err) {
      setIsRecording(false);
      setError("Microphone access is required for voice chat.");
      console.error(err);
    }
  };

  const latestPetitionDraftMeta = useMemo(() => {
    const latestAssistantIndex = [...messages]
      .map((message, index) => ({ message, index }))
      .reverse()
      .find(
        ({ message }) => message.role === "assistant" && message.petitionDraft,
      )?.index;

    if (latestAssistantIndex === undefined) {
      return null;
    }

    const assistantMessage = messages[latestAssistantIndex];
    const petitionDraft = assistantMessage.petitionDraft;
    if (!petitionDraft) {
      return null;
    }

    const userPrompt = [...messages.slice(0, latestAssistantIndex)]
      .reverse()
      .find((message) => message.role === "user")?.content;

    return {
      messageId: assistantMessage.id,
      petitionDraft,
      userPrompt: userPrompt ?? "Prompt not available.",
    };
  }, [messages]);

  const showPetitionWorkspace =
    activeMode === "petition" && Boolean(latestPetitionDraftMeta);

  return (
    <div className="app-shell">
      <main className="layout">
        <Sidebar
          sessionId={sessionId}
          filter={filter}
          languageHint={languageHint}
          onFilterChange={setFilter}
          onLanguageChange={setLanguageHint}
          onReset={handleReset}
        />

        <section className="chat-panel">
          <header className="px-5 py-2.5 border-b border-slate-100 flex items-center justify-between gap-4">
            <div className="flex items-center gap-4 min-w-0">
              <h2 className="text-[1.65rem] font-bold text-brand-primary tracking-tight leading-none whitespace-nowrap font-manrope">
                Lawgic AI
              </h2>
              <div className="inline-flex rounded-xl border border-slate-200 bg-slate-50 p-1">
                <button
                  type="button"
                  onClick={() => setActiveMode("chat")}
                  className={`px-4 py-1.5 text-xs font-semibold rounded-lg transition-colors ${
                    activeMode === "chat"
                      ? "bg-white text-brand-primary shadow-sm"
                      : "text-slate-500 hover:text-slate-700"
                  }`}
                >
                  Legal Chat
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setActiveMode("petition");
                    setFilter("bare_act");
                  }}
                  className={`px-4 py-1.5 text-xs font-semibold rounded-lg transition-colors ${
                    activeMode === "petition"
                      ? "bg-white text-brand-primary shadow-sm"
                      : "text-slate-500 hover:text-slate-700"
                  }`}
                >
                  Petition Drafting
                </button>
              </div>
            </div>
            <button
              onClick={handleReset}
              className="bg-brand-primary text-white px-4 py-1.5 rounded-lg text-sm font-medium hover:bg-brand-secondary transition-colors whitespace-nowrap"
            >
              + New Chat
            </button>
          </header>

          <div
            className={`flex-1 flex ${
              showPetitionWorkspace
                ? "px-0 py-2 justify-start overflow-hidden"
                : "px-2 py-3 md:px-3 md:py-3 justify-center overflow-y-auto"
            }`}
          >
            {messages.length === 0 ? (
              <div className="flex flex-col pt-7 w-full">
                <h1 className="text-[2.05rem] font-extrabold text-brand-primary leading-tight mb-3 font-manrope">
                  {activeMode === "petition"
                    ? "Draft a Court-Ready Petition"
                    : "Welcome to Lawgic AI"}
                </h1>
                <p className="text-brand-secondary text-[0.96rem] max-w-2xl mb-8 leading-relaxed">
                  {activeMode === "petition"
                    ? "Describe your matter in natural language. Lawgic will extract intent, retrieve relevant bare act sections, and generate a professionally structured petition draft."
                    : "Your AI-powered assistant for legal research, case law analysis, and drafting."}
                  <br />
                  {activeMode === "petition"
                    ? "You will receive an editor-style petition format with section-wise structure and source-backed legal citations."
                    : "Instantly retrieve statutes, summarize judgments, and generate legal documents with precision."}
                </p>

                <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                  {activeMode === "petition" ? (
                    <>
                      {petitionTestPrompts.map((item, index) => (
                        <button
                          key={item.title}
                          onClick={() => handleSend(item.prompt)}
                          className="bg-white border flex flex-col items-start border-slate-200 p-4 rounded-xl text-left hover:shadow-md transition-shadow cursor-pointer"
                        >
                          <div className="h-7 w-7 bg-teal-50 text-brand-tertiary flex items-center justify-center rounded-lg mb-2.5">
                            {index % 2 === 0 ? <FiFileText /> : <FiBookOpen />}
                          </div>
                          <h3 className="font-semibold text-slate-800 text-sm mb-1">
                            {item.title}
                          </h3>
                          <p className="text-[0.72rem] text-slate-400 uppercase font-bold tracking-wider">
                            {item.subtitle}
                          </p>
                        </button>
                      ))}
                    </>
                  ) : (
                    <>
                      <button
                        onClick={() =>
                          handleSend("Summarize Section 138 of NI Act")
                        }
                        className="bg-white border flex flex-col items-start border-slate-200 p-4 rounded-xl text-left hover:shadow-md transition-shadow cursor-pointer"
                      >
                        <div className="h-7 w-7 bg-teal-50 text-brand-tertiary flex items-center justify-center rounded-lg mb-2.5">
                          <FiFileText />
                        </div>
                        <h3 className="font-semibold text-slate-800 text-sm mb-1">
                          Summarize Section 138 of NI Act
                        </h3>
                        <p className="text-[0.72rem] text-slate-400 uppercase font-bold tracking-wider">
                          Legal Briefing
                        </p>
                      </button>

                      <button
                        onClick={() =>
                          handleSend(
                            "Find latest Supreme Court cases on Contract Law",
                          )
                        }
                        className="bg-white border flex flex-col items-start border-slate-200 p-4 rounded-xl text-left hover:shadow-md transition-shadow cursor-pointer"
                      >
                        <div className="h-7 w-7 bg-teal-50 text-brand-tertiary flex items-center justify-center rounded-lg mb-2.5">
                          <FiBookOpen />
                        </div>
                        <h3 className="font-semibold text-slate-800 text-sm mb-1">
                          Find latest Supreme Court cases on Contract Law
                        </h3>
                        <p className="text-[0.72rem] text-slate-400 uppercase font-bold tracking-wider">
                          Case Law Finder
                        </p>
                      </button>
                    </>
                  )}
                </div>
              </div>
            ) : showPetitionWorkspace && latestPetitionDraftMeta ? (
              <div className="w-full petition-workspace-frame">
                <PetitionDraftWorkspace
                  petition={latestPetitionDraftMeta.petitionDraft}
                  promptText={latestPetitionDraftMeta.userPrompt}
                  onViewSources={() =>
                    handleOpenSources(
                      latestPetitionDraftMeta.messageId,
                      latestPetitionDraftMeta.petitionDraft.citations ?? [],
                    )
                  }
                />
              </div>
            ) : (
              <div className="w-full max-w-208 flex flex-col gap-5">
                {messages.map((msg) => (
                  <MessageBubble
                    key={msg.id}
                    message={msg}
                    onViewSources={handleOpenSources}
                  />
                ))}

                {error && (
                  <div className="bg-red-50 text-red-600 p-4 rounded-xl flex items-center gap-3 text-sm">
                    <FiAlertCircle />
                    <span>{error}</span>
                  </div>
                )}
                <div
                  ref={messagesEndRef}
                  className="w-full shrink-0 min-h-45"
                />
              </div>
            )}
          </div>

          {!showPetitionWorkspace && (
            <div ref={composerDockRef} className="composer-dock">
              {isRecording && (
                <div className="absolute -top-12 left-1/2 -translate-x-1/2 bg-white px-4 py-2 rounded-full shadow border border-slate-100 flex items-center gap-2 text-xs font-medium text-slate-600">
                  <div className="w-2 h-2 rounded-full bg-red-500 animate-pulse"></div>
                  LISTENING{" "}
                  <span className="bg-blue-50 text-blue-600 px-2 py-0.5 rounded ml-1">
                    {formatDurationClock(recordingSeconds)}
                  </span>
                </div>
              )}

              <textarea
                ref={queryInputRef}
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                onInput={resizeQueryInput}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && !e.shiftKey) {
                    e.preventDefault();
                    void handleSend();
                  }
                }}
                placeholder={
                  activeMode === "petition"
                    ? "Describe facts, parties, and relief sought to draft a petition..."
                    : "Ask a legal question or tap mic..."
                }
                className="chat-input"
                rows={1}
              />

              {voiceEnabled && activeMode === "chat" && (
                <button
                  type="button"
                  className={`mic-hero-btn ${isRecording ? "recording" : ""}`}
                  onClick={() => void handleVoiceRecordToggle()}
                  disabled={loading && !isRecording}
                  aria-label={
                    isRecording ? "Stop recording" : "Start voice input"
                  }
                  title={isRecording ? "Stop recording" : "Start voice input"}
                >
                  {isRecording ? <FiSquare size={20} /> : <FiMic size={24} />}
                </button>
              )}

              <button
                type="button"
                className="send-btn-small mr-2 bg-brand-primary text-white hover:bg-brand-secondary disabled:opacity-50 disabled:bg-slate-200 disabled:text-slate-400 disabled:cursor-not-allowed"
                onClick={() => void handleSend()}
                disabled={!query.trim() || loading}
                aria-label={
                  activeMode === "petition"
                    ? "Generate petition draft"
                    : "Send message"
                }
                title={
                  activeMode === "petition"
                    ? "Generate petition draft"
                    : "Send message"
                }
              >
                <FiSend size={16} />
              </button>
            </div>
          )}

          {sourceModal.open &&
            createPortal(
              <div className="fixed inset-0 z-999 bg-slate-900/35 backdrop-blur-[1px] flex items-center justify-center p-4">
                <div className="w-full max-w-4xl max-h-[80vh] overflow-hidden rounded-2xl bg-white border border-slate-200 shadow-2xl">
                  <div className="px-5 py-4 border-b border-slate-200 flex items-center justify-between">
                    <div>
                      <h3 className="text-base font-bold text-brand-primary">
                        Sources
                      </h3>
                      <p className="text-[12px] text-slate-500 mt-0.5">
                        {sourceModal.citations.length} legal source
                        {sourceModal.citations.length === 1 ? "" : "s"} found
                      </p>
                    </div>
                    <button
                      type="button"
                      onClick={handleCloseSources}
                      className="h-8 w-8 rounded-lg border border-slate-200 text-slate-500 hover:text-slate-700 hover:bg-slate-50 transition-colors"
                      aria-label="Close sources modal"
                    >
                      ×
                    </button>
                  </div>

                  <div className="p-4 overflow-y-auto max-h-[calc(78vh-74px)] space-y-3">
                    {sourceModal.citations.map((citation, idx) => {
                      const sourceFile = citation.source_file?.trim();
                      const isClickable = Boolean(sourceFile);
                      const sourceName = sourceFile
                        ? sourceFile.split(/[\\/]/).pop() || sourceFile
                        : "No source file available";
                      const sourceNameWithoutExt = sourceName.replace(
                        /\.pdf$/i,
                        "",
                      );
                      const formattedDocType = toTitleCase(
                        citation.doc_type || "Legal Document",
                      );
                      const formattedFileName =
                        toTitleCase(sourceNameWithoutExt);
                      const chunkPreview =
                        citation.chunk_preview?.trim() ||
                        "No chunk preview available for this source.";
                      const isExpanded = expandedSourceIndexes.includes(idx);
                      const accordionPanelId = `source-accordion-panel-${sourceModal.messageId ?? "msg"}-${idx}`;

                      return (
                        <article
                          key={`${sourceModal.messageId ?? "msg"}-${idx}`}
                          className={`w-full rounded-xl border overflow-hidden transition-colors ${
                            isExpanded
                              ? "border-slate-300 bg-slate-50/60"
                              : "border-slate-200 bg-white"
                          }`}
                        >
                          <div className="px-3.5 py-3">
                            <div className="flex items-center gap-2.5">
                              <button
                                type="button"
                                onClick={() => toggleSourceAccordion(idx)}
                                aria-controls={accordionPanelId}
                                className="flex-1 min-w-0 text-left"
                              >
                                <div className="flex items-center gap-2.5">
                                  <span
                                    className={`shrink-0 transition-transform duration-200 ${
                                      isExpanded ? "rotate-180" : "rotate-0"
                                    }`}
                                  >
                                    <FiChevronDown
                                      className="text-slate-500"
                                      size={16}
                                    />
                                  </span>
                                  <p className="text-sm font-semibold text-brand-primary leading-snug line-clamp-1 wrap-break-word">
                                    {`${formattedFileName}.pdf`}
                                  </p>
                                </div>
                              </button>

                              <button
                                type="button"
                                onClick={() =>
                                  isClickable && openCitationPdf(citation)
                                }
                                disabled={!isClickable}
                                className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-[11px] font-bold whitespace-nowrap transition-colors ${
                                  isClickable
                                    ? "border-teal-200 text-brand-tertiary bg-teal-50 hover:bg-teal-100"
                                    : "border-slate-200 text-slate-400 bg-slate-100 cursor-not-allowed"
                                }`}
                              >
                                <FiExternalLink size={12} />
                                {isClickable ? "View PDF" : "Unavailable"}
                              </button>
                            </div>

                            <div
                              id={accordionPanelId}
                              className={`grid transition-all duration-300 ease-out ${
                                isExpanded
                                  ? "grid-rows-[1fr] opacity-100 mt-3"
                                  : "grid-rows-[0fr] opacity-0 mt-0"
                              }`}
                            >
                              <div className="overflow-hidden">
                                <div className="rounded-lg border border-slate-200 bg-white p-3">
                                  <div className="flex flex-wrap items-center gap-2 text-[11px] text-slate-500 mb-2">
                                    <span className="rounded bg-slate-100 px-2 py-0.5 font-semibold text-slate-600">
                                      {formattedDocType}
                                    </span>
                                    {citation.page_start && (
                                      <span className="rounded bg-slate-100 px-2 py-0.5 font-semibold text-slate-600">
                                        Page {citation.page_start}
                                      </span>
                                    )}
                                  </div>
                                  <p className="text-[13px] leading-relaxed text-slate-700 wrap-break-word">
                                    {chunkPreview}
                                  </p>
                                </div>
                              </div>
                            </div>
                          </div>
                        </article>
                      );
                    })}
                  </div>
                </div>
              </div>,
              document.body,
            )}

          {pdfViewer.open &&
            createPortal(
              <div className="fixed inset-0 z-1100 bg-slate-950/50 backdrop-blur-[1px] flex items-center justify-center p-3 md:p-5">
                <div className="w-full max-w-6xl h-[90vh] overflow-hidden rounded-2xl bg-white border border-slate-200 shadow-2xl flex flex-col">
                  <div className="px-4 py-3 border-b border-slate-200 flex items-center justify-between gap-3 bg-slate-50">
                    <h3 className="text-sm md:text-base font-bold text-brand-primary line-clamp-1 wrap-break-word">
                      {pdfViewer.title}
                    </h3>
                    <button
                      type="button"
                      onClick={closePdfViewer}
                      className="h-8 w-8 rounded-lg border border-slate-200 text-slate-600 hover:text-slate-800 hover:bg-white transition-colors"
                      aria-label="Close PDF preview"
                    >
                      ×
                    </button>
                  </div>

                  <div className="flex-1 bg-slate-100">
                    <iframe
                      src={pdfViewer.url}
                      title={pdfViewer.title || "PDF Preview"}
                      className="w-full h-full border-0"
                    />
                  </div>
                </div>
              </div>,
              document.body,
            )}
        </section>
      </main>
    </div>
  );
}

export default App;
