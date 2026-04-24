import { useState } from 'react';
import { AnimatePresence, motion } from 'framer-motion';
import { FiRotateCcw, FiFileText, FiBookOpen, FiLayers, FiChevronLeft, FiChevronRight, FiGlobe } from 'react-icons/fi';
import type { DocTypeFilter } from '../types/chat';

interface SidebarProps {
  sessionId: string;
  filter: DocTypeFilter;
  languageHint: string | null;
  onFilterChange: (value: DocTypeFilter) => void;
  onLanguageChange: (value: string | null) => void;
  onReset: () => void;
}

export function Sidebar({
  filter,
  languageHint,
  onFilterChange,
  onLanguageChange,
  onReset,
}: SidebarProps) {
  const [isCollapsed, setIsCollapsed] = useState(true);

  const navButtonClass = (active: boolean) =>
    `w-full flex items-center ${isCollapsed ? 'justify-center' : 'justify-start'} gap-4 px-3 py-3 rounded-[12px] text-[13px] font-semibold transition-all cursor-pointer ${
      active
        ? 'bg-[var(--color-brand-primary)] text-white shadow-md shadow-[var(--color-brand-primary)]/20'
        : 'text-slate-600 hover:bg-[#F1F5F9] hover:text-[var(--color-brand-primary)]'
    }`;

  return (
    <motion.aside
      className="sidebar p-3 flex flex-col h-full bg-[#FBFCFD] shadow-none border-r border-slate-200 z-10 shrink-0 font-inter"
      initial={false}
      animate={{ width: isCollapsed ? 86 : 280 }}
      transition={{ duration: 0.28, ease: [0.4, 0, 0.2, 1] }}
    >
      <div className="mb-8 flex items-center justify-between gap-2 pl-1">
        <div className="shrink-0 opacity-90">
          <img
            src="/legal-hammer-symbol.svg"
            alt="Lawgic AI logo"
            className="h-6 w-6 object-contain"
          />
        </div>
        <AnimatePresence initial={false}>
          {!isCollapsed && (
            <motion.div
              initial={{ opacity: 0, x: -8 }}
              animate={{ opacity: 1, x: 0 }}
              exit={{ opacity: 0, x: -8 }}
              transition={{ duration: 0.18 }}
              className="flex-1 overflow-hidden"
            >
              <h1 className="text-[16px] font-extrabold text-brand-primary tracking-tight font-manrope flex items-center whitespace-nowrap">
                Lawgic AI
              </h1>
            </motion.div>
          )}
        </AnimatePresence>
        <button
          type="button"
          onClick={() => setIsCollapsed((prev) => !prev)}
          aria-label={isCollapsed ? 'Expand sidebar' : 'Collapse sidebar'}
          className="h-8 w-8 shrink-0 rounded-lg border border-slate-200 bg-white text-slate-600 hover:text-brand-primary hover:border-slate-300 hover:bg-slate-50 transition-colors flex items-center justify-center"
          title={isCollapsed ? 'Expand sidebar' : 'Collapse sidebar'}
        >
          {isCollapsed ? <FiChevronRight size={15} /> : <FiChevronLeft size={15} />}
        </button>
      </div>

      <div className="flex-1 overflow-y-auto">
        <nav className="mb-8">
          <AnimatePresence initial={false}>
            {!isCollapsed && (
              <motion.p
                initial={{ opacity: 0, y: -2 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -2 }}
                transition={{ duration: 0.15 }}
                className="text-[9px] uppercase font-bold text-slate-400/80 tracking-widest mb-3 pl-3"
              >
                Knowledge Base
              </motion.p>
            )}
          </AnimatePresence>
          <ul className="space-y-1.5">
             <li>
                <button 
                   onClick={() => onFilterChange(null)}
                   className={navButtonClass(filter === null)}
                   title="All"
                >
                   <FiLayers size={16} strokeWidth={2.5} className={`${filter === null ? 'opacity-100' : 'opacity-60'}`} /> 
                   <AnimatePresence initial={false}>
                     {!isCollapsed && (
                       <motion.span
                         initial={{ opacity: 0, x: -6 }}
                         animate={{ opacity: 1, x: 0 }}
                         exit={{ opacity: 0, x: -6 }}
                         transition={{ duration: 0.15 }}
                       >
                         All
                       </motion.span>
                     )}
                   </AnimatePresence>
                </button>
             </li>
             <li>
                <button 
                   onClick={() => onFilterChange('bare_act')}
                   className={navButtonClass(filter === 'bare_act')}
                   title="Bare Acts"
                >
                   <FiBookOpen size={16} strokeWidth={2.5} className={`${filter === 'bare_act' ? 'opacity-100' : 'opacity-60'}`} /> 
                   <AnimatePresence initial={false}>
                     {!isCollapsed && (
                       <motion.span
                         initial={{ opacity: 0, x: -6 }}
                         animate={{ opacity: 1, x: 0 }}
                         exit={{ opacity: 0, x: -6 }}
                         transition={{ duration: 0.15 }}
                       >
                         Bare Acts
                       </motion.span>
                     )}
                   </AnimatePresence>
                </button>
             </li>
             <li>
                <button 
                   onClick={() => onFilterChange('judgement')}
                   className={navButtonClass(filter === 'judgement')}
                   title="Judgements"
                >
                   <FiFileText size={16} strokeWidth={2.5} className={`${filter === 'judgement' ? 'opacity-100' : 'opacity-60'}`} /> 
                   <AnimatePresence initial={false}>
                     {!isCollapsed && (
                       <motion.span
                         initial={{ opacity: 0, x: -6 }}
                         animate={{ opacity: 1, x: 0 }}
                         exit={{ opacity: 0, x: -6 }}
                         transition={{ duration: 0.15 }}
                       >
                         Judgements
                       </motion.span>
                     )}
                   </AnimatePresence>
                </button>
             </li>
          </ul>
        </nav>

        <div className="mb-6">
          <AnimatePresence initial={false}>
            {!isCollapsed && (
              <motion.p
                initial={{ opacity: 0, y: -2 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -2 }}
                transition={{ duration: 0.15 }}
                className="text-[9px] uppercase font-bold text-slate-400/80 mb-3 tracking-widest pl-3"
              >
                Language
              </motion.p>
            )}
          </AnimatePresence>

          {isCollapsed ? (
            <div className="mx-auto w-max">
              <button
                type="button"
                onClick={() => onLanguageChange(languageHint === 'en' ? 'hi' : 'en')}
                title={`Language: ${languageHint === 'hi' ? 'Hindi' : languageHint === 'en' ? 'English' : 'Auto'}`}
                className="h-10 w-10 rounded-xl border border-slate-200 bg-white text-slate-600 hover:text-brand-primary hover:border-slate-300 hover:bg-slate-50 transition-colors flex items-center justify-center"
              >
                <FiGlobe size={16} />
              </button>
            </div>
          ) : (
            <div className="flex bg-[#F1F5F9] p-1.5 rounded-[14px] mx-2 shadow-inner">
              <button 
                onClick={() => onLanguageChange(null)}
                className={`flex-1 py-1.5 rounded-[10px] text-[11px] font-bold transition-all cursor-pointer ${languageHint === null ? 'bg-brand-primary text-white shadow-md' : 'text-slate-500 hover:text-slate-700'}`}
              >
                Auto
              </button>
              <button 
                onClick={() => onLanguageChange('en')}
                className={`flex-1 py-1.5 rounded-[10px] text-[11px] font-bold transition-all cursor-pointer ${languageHint === 'en' ? 'bg-brand-primary text-white shadow-md' : 'text-slate-500 hover:text-slate-700'}`}
              >
                English
              </button>
              <button 
                onClick={() => onLanguageChange('hi')}
                className={`flex-1 py-1.5 rounded-[10px] text-[11px] font-bold transition-all cursor-pointer ${languageHint === 'hi' ? 'bg-brand-primary text-white shadow-md' : 'text-slate-500 hover:text-slate-700'}`}
              >
                Hindi
              </button>
            </div>
          )}

          <AnimatePresence initial={false}>
            {!isCollapsed && (
              <motion.p
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                exit={{ opacity: 0 }}
                transition={{ duration: 0.15 }}
                className="text-[10px] text-slate-400 mt-4 text-center font-medium"
              >
                Selecting translates all legal dictions
              </motion.p>
            )}
          </AnimatePresence>
        </div>
      </div>

      <div className="mt-auto">
        <button
          type="button"
          onClick={onReset}
          className={`w-full flex items-center justify-center ${isCollapsed ? '' : 'gap-2'} bg-red-50 hover:bg-red-100 text-red-600 font-bold text-sm py-3 px-4 rounded-xl transition-colors border border-red-100`}
          title="Reset Memory"
        >
          <FiRotateCcw size={16} />
          <AnimatePresence initial={false}>
            {!isCollapsed && (
              <motion.span
                initial={{ opacity: 0, x: -6 }}
                animate={{ opacity: 1, x: 0 }}
                exit={{ opacity: 0, x: -6 }}
                transition={{ duration: 0.15 }}
              >
                Reset Memory
              </motion.span>
            )}
          </AnimatePresence>
        </button>
      </div>
    </motion.aside>
  );
}
