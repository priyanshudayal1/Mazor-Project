import { useEffect, useRef, useState } from 'react';
import { FiFileText } from 'react-icons/fi';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import type { Citation, UIMessage } from '../types/chat';
import { PetitionDraftEditor } from './PetitionDraftEditor';

function formatDurationClock(totalSeconds: number): string {
  const safe = Math.max(0, Math.floor(totalSeconds));
  const hours = Math.floor(safe / 3600);
  const minutes = Math.floor((safe % 3600) / 60);
  const seconds = safe % 60;

  if (hours > 0) {
    return `${hours.toString().padStart(2, '0')}:${minutes
      .toString()
      .padStart(2, '0')}:${seconds.toString().padStart(2, '0')}`;
  }

  return `${minutes.toString().padStart(2, '0')}:${seconds
    .toString()
    .padStart(2, '0')}`;
}

function normalizeMarkdownContent(content: string): string {
  return content
    .replace(/<\s*br\s*\/?\s*>/gi, '\n')
    .replace(/<\s*p\s*>/gi, '')
    .replace(/<\s*\/\s*p\s*>/gi, '\n\n')
    .replace(/&nbsp;/gi, ' ')
    .replace(/\n{3,}/g, '\n\n')
    .trim();
}

interface MessageBubbleProps {
  message: UIMessage;
  onViewSources: (messageId: string, citations: Citation[]) => void;
}

export function MessageBubble({ message, onViewSources }: MessageBubbleProps) {
  const isUser = message.role === 'user';
  const normalizedContent = normalizeMarkdownContent(message.content);
  const [isPlaying, setIsPlaying] = useState(false);
  const [duration, setDuration] = useState(0);
  const [currentTime, setCurrentTime] = useState(0);
  const [playbackRate, setPlaybackRate] = useState(1);
  const audioRef = useRef<HTMLAudioElement | null>(null);

  useEffect(() => {
    const audioEl = audioRef.current;
    if (!audioEl || !message.audioDataUrl) return;

    audioEl.playbackRate = playbackRate;
    const tryAutoplay = async () => {
      try {
        await audioEl.play();
        setIsPlaying(true);
      } catch {
        setIsPlaying(false);
      }
    };
    void tryAutoplay();
  }, [message.audioDataUrl, playbackRate]);

  if (isUser) {
    return (
      <article className="flex justify-end mb-6">
        <div className="message-user shadow-sm">
          <div className="message-content">
            <ReactMarkdown
              remarkPlugins={[remarkGfm]}
              components={{
                a: ({ ...props }) => <a {...props} target="_blank" rel="noreferrer" className="text-blue-600 underline hover:text-blue-800" />,
              }}
            >
              {normalizedContent}
            </ReactMarkdown>
          </div>
          <div className="text-[10px] text-right mt-2 text-blue-900/60 font-semibold font-inter">
            {new Date(message.createdAt).toLocaleTimeString([], {hour: '2-digit', minute:'2-digit'})}
          </div>
        </div>
      </article>
    );
  }

  // Assistant Bubble
  const showThinkingCard = message.isStreaming && !message.content.trim();
  const progressSteps = message.thinkingSteps ?? [];

  const stageDescriptions: Record<string, string[]> = {
    understanding: [
      'Identify the core legal issue from your question.',
      'Lock jurisdiction and legal context from available clues.',
      'Set response tone for precise legal information delivery.',
    ],
    retrieval: [
      'Search the legal corpus using rewritten query context.',
      'Merge bare acts and judgement evidence where relevant.',
      'Prioritize the strongest cited chunks for answer grounding.',
    ],
    drafting: [
      'Build a structured response from retrieved legal context.',
      'Keep citations and legal phrasing clear and verifiable.',
      'Preserve user language preference and legal clarity.',
    ],
    voice: [
      'Validate response for policy-safe legal wording.',
      'Finalize citations and disclaimer consistency.',
      'Generate optional voice output if available.',
    ],
  };

  return (
    <article className="flex justify-start mb-6">
      <div className="message-assistant w-full shadow-sm">
        <div className="flex items-center justify-between mb-4">
          <div className="flex items-center gap-1.5 text-[10px] uppercase font-bold tracking-wider text-brand-tertiary bg-teal-50 px-2.5 py-1 rounded-full border border-teal-100/50">
            <img
              src="/legal-hammer-symbol.svg"
              alt="Lawgic AI logo"
              className="h-3.5 w-3.5 object-contain"
            />
            <span>Lawgic AI</span>
          </div>
          
           {message.citations && message.citations.length > 0 && (
             <div className="bg-[#4CE4B0] text-teal-900 text-[10px] uppercase font-extrabold tracking-wide px-2.5 py-1 rounded shadow-sm shadow-teal-500/20">
                Source [{message.citations.length}]
             </div>
          )}
        </div>

        {message.isGeneratingAudio && (
          <div className="mb-4 rounded-xl border border-blue-100 bg-blue-50/80 px-3 py-2.5">
            <div className="flex items-center justify-between gap-2">
              <span className="text-[11px] font-semibold text-blue-700">Generating voice response...</span>
              <div className="flex items-center gap-1">
                <span className="w-1.5 h-1.5 rounded-full bg-blue-500 animate-bounce bounce-delay-0" />
                <span className="w-1.5 h-1.5 rounded-full bg-blue-500 animate-bounce bounce-delay-120" />
                <span className="w-1.5 h-1.5 rounded-full bg-blue-500 animate-bounce bounce-delay-240" />
              </div>
            </div>
          </div>
        )}

        {message.audioDataUrl && (
          <div className="mb-5 bg-slate-50 border border-slate-100 p-3 rounded-xl shadow-[inset_0_2px_4px_rgba(0,0,0,0.02)]">
            <audio
              ref={audioRef}
              src={message.audioDataUrl}
              className="hidden"
              onLoadedMetadata={(e) => setDuration(e.currentTarget.duration || 0)}
              onTimeUpdate={(e) => setCurrentTime(e.currentTarget.currentTime || 0)}
              onEnded={() => setIsPlaying(false)}
              onPause={() => setIsPlaying(false)}
              onPlay={() => setIsPlaying(true)}
            />

            <div className="flex items-center gap-2 mb-2">
              <button
                type="button"
                onClick={() => {
                  const audioEl = audioRef.current;
                  if (!audioEl) return;
                  if (audioEl.paused) {
                    void audioEl.play();
                  } else {
                    audioEl.pause();
                  }
                }}
                className="px-3 py-1.5 rounded-lg text-xs font-semibold bg-brand-primary text-white hover:bg-brand-secondary transition-colors"
              >
                {isPlaying ? 'Pause' : 'Play'}
              </button>

              <button
                type="button"
                onClick={() => {
                  const audioEl = audioRef.current;
                  if (!audioEl) return;
                  audioEl.currentTime = 0;
                  void audioEl.play();
                }}
                className="px-3 py-1.5 rounded-lg text-xs font-semibold bg-white border border-slate-200 text-slate-700 hover:bg-slate-50 transition-colors"
              >
                Replay
              </button>

              <select
                value={playbackRate}
                onChange={(e) => {
                  const nextRate = Number(e.target.value);
                  setPlaybackRate(nextRate);
                  if (audioRef.current) audioRef.current.playbackRate = nextRate;
                }}
                title="Playback speed"
                className="ml-auto text-xs rounded-md border border-slate-200 px-2 py-1 bg-white"
              >
                <option value={0.75}>0.75x</option>
                <option value={1}>1.0x</option>
                <option value={1.25}>1.25x</option>
                <option value={1.5}>1.5x</option>
              </select>
            </div>

            <progress
              className="audio-progress-bar mt-0.5"
              max={duration > 0 ? duration : 1}
              value={currentTime}
            />
            <div className="mt-1 text-[10px] text-slate-500">
              {formatDurationClock(currentTime)} / {formatDurationClock(duration)}
            </div>
          </div>
        )}

        {message.audioError && !message.audioDataUrl && !message.isGeneratingAudio && (
          <div className="mb-4 rounded-xl border border-amber-200 bg-amber-50 px-3 py-2 text-[11px] text-amber-800">
            Voice unavailable for this response. Text answer is ready.
          </div>
        )}

        {showThinkingCard ? (
          <div className="rounded-xl border border-slate-200 bg-slate-50/80 p-3.5 sm:p-4">
            <div className="text-[10px] font-bold tracking-[0.14em] uppercase text-brand-primary">
              Research Process
            </div>
            <div className="mt-3.5 space-y-3">
              {progressSteps.length > 0 ? progressSteps.map((step, index) => {
                const isCompleted = step.status === 'done';
                const isActive = step.status === 'active';
                const isPending = step.status === 'pending';
                const details = stageDescriptions[step.stage] ?? [];

                return (
                  <div
                    key={step.stage}
                    className={`relative rounded-lg pl-7 pr-2 py-1 ${isActive ? 'thinking-step-active' : ''}`}
                  >
                    <span
                      className={`absolute left-0 top-1 h-3.5 w-3.5 rounded-full border transition-all ${
                        isCompleted
                          ? 'bg-emerald-500 border-emerald-500'
                          : isActive
                            ? 'bg-brand-primary border-brand-primary thinking-dot-glitter'
                            : 'bg-white border-slate-400'
                      }`}
                    />
                    {index < progressSteps.length - 1 && (
                      <span className="absolute left-1.5 top-5 h-[calc(100%+6px)] w-px bg-slate-300" />
                    )}

                    <p
                      className={`${isCompleted
                        ? 'text-emerald-700 font-semibold'
                        : isActive
                          ? 'text-brand-primary font-semibold'
                          : 'text-slate-500 font-medium'} text-[15px] leading-tight transition-colors font-manrope`}
                    >
                      {step.label}
                    </p>

                    {(isActive || isCompleted) && details.length > 0 && (
                      <div className="mt-1 text-[11.5px] text-slate-600 leading-relaxed space-y-0.5 pr-1">
                        {details.map((line) => (
                          <p key={`${step.stage}-${line}`}>{line}</p>
                        ))}
                      </div>
                    )}

                    {isPending && (
                      <p className="mt-1.5 text-[12px] text-slate-400">Waiting for previous step...</p>
                    )}
                  </div>
                );
              }) : (
                <div className="flex items-center gap-2.5">
                  <span className="h-2.5 w-2.5 rounded-full bg-brand-primary animate-pulse" />
                  <span className="text-[12px] text-brand-primary font-semibold">
                    Preparing response
                  </span>
                </div>
              )}
            </div>
          </div>
        ) : (
          message.petitionDraft ? (
            <PetitionDraftEditor
              petition={message.petitionDraft}
              onViewSources={() => onViewSources(message.id, message.petitionDraft?.citations ?? [])}
            />
          ) : (
            <div className="message-content text-[15px] leading-relaxed text-slate-800">
              <ReactMarkdown
                remarkPlugins={[remarkGfm]}
                components={{
                  a: ({ ...props }) => <a {...props} target="_blank" rel="noreferrer" className="text-teal-700 underline font-medium hover:text-teal-900" />,
                  p: ({ ...props }) => <p {...props} className="mb-4 last:mb-0" />,
                  strong: ({ ...props }) => <strong {...props} className="font-bold text-slate-900" />
                }}
              >
                {normalizedContent}
              </ReactMarkdown>
            </div>
          )
        )}

        {message.isStreaming && message.content.trim() && (
          <div className="mt-2 flex items-center gap-2 text-[11px] text-slate-500">
            <span>Refining answer</span>
            <div className="flex gap-1">
              <span className="w-1.5 h-1.5 rounded-full bg-brand-tertiary animate-bounce bounce-delay-0" />
              <span className="w-1.5 h-1.5 rounded-full bg-brand-tertiary animate-bounce bounce-delay-120" />
              <span className="w-1.5 h-1.5 rounded-full bg-brand-tertiary animate-bounce bounce-delay-240" />
            </div>
          </div>
        )}

        {(!message.petitionDraft && message.citations && message.citations.length > 0) && (
          <div className="mt-5 pt-4">
            <button
              type="button"
              onClick={() => onViewSources(message.id, message.citations ?? [])}
              className="inline-flex items-center gap-2 rounded-xl border border-slate-200 bg-white px-3 py-2 text-[12px] font-semibold text-brand-primary hover:bg-slate-50 hover:border-slate-300 transition-colors"
            >
              <FiFileText size={14} className="text-brand-primary" />
              View Sources [{message.citations.length}]
            </button>
          </div>
        )}
      </div>
    </article>
  );
}
