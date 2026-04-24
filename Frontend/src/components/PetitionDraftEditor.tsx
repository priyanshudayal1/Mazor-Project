import { FiFileText } from 'react-icons/fi'
import type { PetitionDraftResponse } from '../types/chat'

interface PetitionDraftEditorProps {
  petition: PetitionDraftResponse
  onViewSources: () => void
}

function titleCase(value: string): string {
  return value
    .replace(/[_-]+/g, ' ')
    .replace(/\s+/g, ' ')
    .trim()
    .replace(/\b\w/g, (ch) => ch.toUpperCase())
}

export function PetitionDraftEditor({ petition, onViewSources }: PetitionDraftEditorProps) {
  return (
    <section className="petition-editor-shell">
      <div className="petition-editor-header">
        <div>
          <p className="petition-kicker">Draft Petition</p>
          <h3 className="petition-title">{titleCase(petition.intent.petition_type || 'General Petition')}</h3>
        </div>
        <div className="petition-meta-grid">
          <span>Lang: {petition.language_detected.toUpperCase()}</span>
          <span>Facts: {petition.intent.facts.length}</span>
          <span>Reliefs: {petition.intent.relief_sought.length}</span>
        </div>
      </div>

      <article className="petition-paper">
        {petition.sections.map((section) => (
          <div key={section.section_key} className="petition-section">
            <h4>{section.title}</h4>
            <div
              className="petition-section-preview"
              dangerouslySetInnerHTML={{ __html: section.content }}
            />
            {section.citations.length > 0 && (
              <p className="petition-section-citation-note">
                Supported by {section.citations.length} legal source
                {section.citations.length === 1 ? '' : 's'}.
              </p>
            )}
          </div>
        ))}
      </article>

      {petition.citations.length > 0 && (
        <div className="petition-sources-row">
          <button
            type="button"
            onClick={onViewSources}
            className="inline-flex items-center gap-2 rounded-xl border border-slate-200 bg-white px-3 py-2 text-[12px] font-semibold text-brand-primary hover:bg-slate-50 hover:border-slate-300 transition-colors"
          >
            <FiFileText size={14} className="text-brand-primary" />
            View Petition Sources [{petition.citations.length}]
          </button>
        </div>
      )}
    </section>
  )
}
