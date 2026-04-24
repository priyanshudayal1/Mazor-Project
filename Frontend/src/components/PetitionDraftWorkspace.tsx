import { useMemo, useRef, useState } from "react";
import { EditorContent, useEditor } from "@tiptap/react";
import StarterKit from "@tiptap/starter-kit";
import Underline from "@tiptap/extension-underline";
import Highlight from "@tiptap/extension-highlight";
import TextAlign from "@tiptap/extension-text-align";
import Link from "@tiptap/extension-link";
import Placeholder from "@tiptap/extension-placeholder";
import TextStyle from "@tiptap/extension-text-style";
import Color from "@tiptap/extension-color";
import Table from "@tiptap/extension-table";
import TableCell from "@tiptap/extension-table-cell";
import TableHeader from "@tiptap/extension-table-header";
import TableRow from "@tiptap/extension-table-row";
import {
  FiAlignCenter,
  FiAlignJustify,
  FiAlignLeft,
  FiAlignRight,
  FiBold,
  FiCode,
  FiCornerUpLeft,
  FiCornerUpRight,
  FiDownload,
  FiFileText,
  FiItalic,
  FiLink,
  FiList,
  FiType,
  FiUnderline,
} from "react-icons/fi";
import {
  FaHighlighter,
  FaListOl,
  FaQuoteRight,
  FaStrikethrough,
} from "react-icons/fa";
import type { PetitionDraftResponse, PetitionSection } from "../types/chat";

interface PetitionDraftWorkspaceProps {
  petition: PetitionDraftResponse;
  promptText: string;
  onViewSources: () => void;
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

function escapeHtml(value: string): string {
  return value
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function stripSectionLead(section: PetitionSection): string {
  const content = (section.content || "").trim();
  if (!content) return "";

  const titlePattern = section.title.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  const normalized = content
    .replace(new RegExp(`^${titlePattern}\\s*:?\\s*`, "i"), "")
    .replace(
      /^(heading|parties|petition_title|synopsis|impugned_order|declaration|remedies_exhausted|limitation_delay|facts|grounds|interim_relief|final_prayer|caveat|signature_block|verification_affidavit|prayer|verification)\s*:?\s*/i,
      "",
    )
    .trim();

  return normalized || content;
}

function hasHtmlFragment(value: string): boolean {
  return /<\s*(p|ol|ul|li|strong|em|u|br|table|tbody|tr|td|th)\b|<\s*\/\s*(p|ol|ul|li|strong|em|u|table|tbody|tr|td|th)\s*>/i.test(
    value,
  );
}

function normalizeTitleText(value: string): string {
  return value
    .replace(/<[^>]*>/g, " ")
    .replace(/&nbsp;/gi, " ")
    .replace(/&amp;/gi, "&")
    .replace(/\s+/g, " ")
    .trim()
    .toLowerCase();
}

function stripDuplicateHtmlSectionTitle(content: string, displayTitle: string): string {
  const trimmed = (content || "").trim();
  if (!trimmed) return "";

  const firstBlockMatch = trimmed.match(
    /^<p>\s*(?:<strong>)?\s*([\s\S]*?)\s*(?:<\/strong>)?\s*<\/p>\s*/i,
  );
  if (!firstBlockMatch) return trimmed;

  const firstBlockText = normalizeTitleText(firstBlockMatch[1]);
  const titleText = normalizeTitleText(displayTitle);
  if (!firstBlockText || firstBlockText !== titleText) return trimmed;

  return trimmed.slice(firstBlockMatch[0].length).trim();
}

function centerHtmlParagraphs(content: string): string {
  return content.replace(/<p>/gi, '<p style="text-align: center">');
}

function addClassToTables(content: string, className: string): string {
  return content.replace(/<table(\s[^>]*)?>/gi, (match, attrs = "") => {
    const attrText = String(attrs || "");
    if (/class\s*=/i.test(attrText)) {
      return match.replace(/class\s*=\s*["']([^"']*)["']/i, (_classMatch, value) => {
        const classes = String(value).split(/\s+/).filter(Boolean);
        return classes.includes(className)
          ? `class="${classes.join(" ")}"`
          : `class="${[...classes, className].join(" ")}"`;
      });
    }
    return `<table${attrText} class="${className}">`;
  });
}

function splitNonEmptyLines(value: string): string[] {
  return value
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter((line) => line.length > 0);
}

function renderTextLinesAsParagraphs(lines: string[]): string {
  return lines.map((line) => `<p>${escapeHtml(line)}</p>`).join("");
}

function renderLinesAsList(lines: string[], ordered: boolean): string {
  const items = lines
    .map((line) =>
      line
        .replace(/^[-*]\s+/, "")
        .replace(/^\d+[.)]\s+/, "")
        .trim(),
    )
    .filter((line) => line.length > 0)
    .map((line) => `<li>${escapeHtml(line)}</li>`)
    .join("");

  if (!items) return "";
  return ordered
    ? `<ol class="legal-numbered-list">${items}</ol>`
    : `<ul class="legal-bullet-list">${items}</ul>`;
}

function renderLegalSection(section: PetitionSection): string {
  const sectionTitleMap: Record<string, string> = {
    heading: "Court Heading",
    parties: "Cause Title / Parties",
    petition_title: "Petition Title",
    synopsis: "Synopsis and List of Dates",
    impugned_order: "Particulars of Impugned Order",
    declaration: "Declaration",
    remedies_exhausted: "Remedies Exhausted",
    limitation_delay: "Limitation / Delay",
    facts: "Facts of the Case",
    grounds: "Grounds",
    interim_relief: "Interim Relief",
    final_prayer: "Final Reliefs / Prayer",
    caveat: "Caveat",
    signature_block: "Place, Date, and Signature Block",
    verification_affidavit: "Verification / Affidavit",
  };
  const displayTitle =
    sectionTitleMap[section.section_key] ??
    toTitleCase(section.title || "Section");

  if (hasHtmlFragment(section.content || "")) {
    const bodyContent = stripDuplicateHtmlSectionTitle(
      section.content,
      displayTitle,
    );

    if (section.section_key === "heading") {
      return `
        <section class="legal-section legal-heading">
          ${centerHtmlParagraphs(bodyContent)}
        </section>
      `;
    }

    if (section.section_key === "parties") {
      return `
        <section class="legal-section legal-parties">
          ${addClassToTables(bodyContent, "legal-party-table")}
        </section>
      `;
    }

    if (section.section_key === "synopsis") {
      return `
        <section class="legal-section">
          <h2 class="legal-section-title">${escapeHtml(displayTitle)}</h2>
          ${addClassToTables(bodyContent, "legal-index-table")}
        </section>
      `;
    }

    if (section.section_key === "petition_title") {
      return `
        <section class="legal-section legal-petition-title">
          ${centerHtmlParagraphs(bodyContent)}
        </section>
      `;
    }

    return `
      <section class="legal-section">
        <h2 class="legal-section-title">${escapeHtml(displayTitle)}</h2>
        ${bodyContent}
      </section>
    `;
  }

  const cleaned = stripSectionLead(section);
  const lines = splitNonEmptyLines(cleaned);
  if (lines.length === 0) return "";

  if (section.section_key === "heading") {
    const titleLine = lines[0];
    const remaining = lines.slice(1);
    return `
      <section class="legal-section legal-heading">
        <h1 style="text-align: center"><u>${escapeHtml(titleLine)}</u></h1>
        ${centerHtmlParagraphs(renderTextLinesAsParagraphs(remaining))}
      </section>
    `;
  }

  const hasBullets = lines.some((line) => /^[-*]\s+/.test(line));
  const hasNumbered = lines.some((line) => /^\d+[.)]\s+/.test(line));

  let bodyHtml = "";
  if (hasNumbered) {
    bodyHtml = renderLinesAsList(lines, true);
  } else if (hasBullets) {
    const useOrdered =
      section.section_key === "facts" ||
      section.section_key === "grounds" ||
      section.section_key === "final_prayer";
    bodyHtml = renderLinesAsList(lines, useOrdered);
  } else {
    bodyHtml = renderTextLinesAsParagraphs(lines);
  }

  return `
    <section class="legal-section">
      <h2 class="legal-section-title">${escapeHtml(displayTitle)}</h2>
      ${bodyHtml}
    </section>
  `;
}

function buildInitialHtml(petition: PetitionDraftResponse): string {
  if (petition.sections.length === 0 && petition.full_text?.trim()) {
    if (
      hasHtmlFragment(petition.full_text) ||
      petition.full_text.includes("<style")
    ) {
      return petition.full_text;
    }
    return `<p>${escapeHtml(petition.full_text).replace(/\n/g, "<br />")}</p>`;
  }

  const sectionsHtml = petition.sections.map(renderLegalSection).join("");
  return `<article class="legal-draft">${sectionsHtml}</article>`;
}

export function PetitionDraftWorkspace({
  petition,
  promptText,
  onViewSources,
}: PetitionDraftWorkspaceProps) {
  const exportRootRef = useRef<HTMLDivElement | null>(null);
  const [activeHeading, setActiveHeading] = useState<
    "paragraph" | "h1" | "h2" | "h3"
  >("paragraph");
  const [isExportingPdf, setIsExportingPdf] = useState(false);
  const [isExportingDocx, setIsExportingDocx] = useState(false);
  const initialContent = useMemo(() => buildInitialHtml(petition), [petition]);

  const editor = useEditor({
    extensions: [
      StarterKit,
      Table.configure({
        resizable: true,
      }),
      TableRow,
      TableHeader,
      TableCell,
      Underline,
      Highlight,
      TextStyle,
      Color,
      Placeholder.configure({
        placeholder: "Draft petition content will appear here...",
      }),
      Link.configure({
        openOnClick: false,
        autolink: true,
      }),
      TextAlign.configure({
        types: ["heading", "paragraph"],
      }),
    ],
    content: initialContent,
    editorProps: {
      attributes: {
        class: "petition-tiptap-editor",
      },
    },
  });

  const applyLink = () => {
    if (!editor) return;

    const previousUrl = editor.getAttributes("link").href as string | undefined;
    const url = window.prompt("Enter link URL", previousUrl ?? "https://");

    if (url === null) return;
    if (url.trim() === "") {
      editor.chain().focus().extendMarkRange("link").unsetLink().run();
      return;
    }

    editor.chain().focus().extendMarkRange("link").setLink({ href: url }).run();
  };

  const setHeading = (value: "paragraph" | "h1" | "h2" | "h3") => {
    if (!editor) return;
    setActiveHeading(value);

    if (value === "paragraph") {
      editor.chain().focus().setParagraph().run();
      return;
    }

    const levelMap = { h1: 1, h2: 2, h3: 3 } as const;
    editor.chain().focus().toggleHeading({ level: levelMap[value] }).run();
  };

  const getPdfFileName = () => {
    const base = toTitleCase(
      petition.intent.petition_type || "petition",
    ).trim();
    const slug = base
      .replace(/[^a-zA-Z0-9\s-]/g, "")
      .replace(/\s+/g, "-")
      .toLowerCase();

    const today = new Date();
    const y = today.getFullYear();
    const m = String(today.getMonth() + 1).padStart(2, "0");
    const d = String(today.getDate()).padStart(2, "0");
    return `${slug || "petition-draft"}-${y}${m}${d}.pdf`;
  };

  const getDocxFileName = () => getPdfFileName().replace(/\.pdf$/i, ".docx");

  const buildExportHtml = () => {
    const content = editor?.getHTML() ?? "";
    return `
      <!doctype html>
      <html>
        <head>
          <meta charset="utf-8" />
          <style>
            body {
              font-family: "Times New Roman", Times, serif;
              font-size: 13.5pt;
              line-height: 1.62;
              color: #000000;
            }
            p {
              margin: 0 0 10pt;
              text-align: justify;
            }
            h1, h2, h3 {
              font-family: "Times New Roman", Times, serif;
              color: #000000;
              font-weight: bold;
            }
            h1 {
              font-size: 15pt;
              text-align: center;
              text-decoration: underline;
            }
            h2 {
              font-size: 13.5pt;
              text-decoration: underline;
            }
            ol, ul {
              margin: 4pt 0 10pt 28pt;
              padding-left: 18pt;
            }
            li {
              margin: 0 0 7pt;
              text-align: justify;
            }
            table {
              width: 100%;
              border-collapse: collapse;
              margin: 6pt 0 10pt;
              table-layout: auto;
            }
            th, td {
              border: 1px solid #bfbfbf;
              padding: 5pt 6pt;
              vertical-align: top;
              text-align: left;
              word-break: normal;
            }
            th {
              font-weight: bold;
            }
            .legal-party-table {
              table-layout: fixed;
            }
            .legal-party-table th:first-child,
            .legal-party-table td:first-child {
              width: 28%;
              white-space: nowrap;
            }
            .legal-party-table th:nth-child(2),
            .legal-party-table td:nth-child(2) {
              width: 7%;
              text-align: center;
              white-space: nowrap;
            }
            .legal-party-table th:nth-child(3),
            .legal-party-table td:nth-child(3) {
              width: 65%;
            }
            .legal-index-table {
              table-layout: fixed;
            }
            .legal-index-table th:first-child,
            .legal-index-table td:first-child {
              width: 12%;
              text-align: center;
              white-space: nowrap;
            }
            .legal-index-table th:nth-child(2),
            .legal-index-table td:nth-child(2) {
              width: 68%;
            }
            .legal-index-table th:nth-child(3),
            .legal-index-table td:nth-child(3) {
              width: 20%;
              text-align: center;
              white-space: nowrap;
            }
            .legal-heading p,
            .legal-petition-title p {
              text-align: center;
            }
            .legal-petition-title {
              text-align: center;
              font-weight: bold;
              text-transform: uppercase;
            }
          </style>
        </head>
        <body>${content}</body>
      </html>
    `;
  };

  const handleDownloadPdf = async () => {
    if (!editor || isExportingPdf) return;

    setIsExportingPdf(true);
    let mountNode: HTMLDivElement | null = null;

    try {
      const module = await import("html2pdf.js");
      const html2pdf = (module.default ?? module) as unknown as (
        source?: HTMLElement,
      ) => {
        set: (options: Record<string, unknown>) => {
          from: (element: HTMLElement) => {
            save: () => Promise<void>;
          };
        };
      };

      const editorRoot = exportRootRef.current?.querySelector(
        ".petition-tiptap-editor",
      ) as HTMLElement | null;

      if (!editorRoot) {
        throw new Error(
          "Could not find petition editor content for PDF export.",
        );
      }

      mountNode = document.createElement("div");
      mountNode.className = "petition-pdf-export-mount";

      const exportNode = document.createElement("div");
      exportNode.className = "petition-pdf-export-root petition-tiptap-editor";
      exportNode.innerHTML = editor.getHTML();

      mountNode.appendChild(exportNode);
      document.body.appendChild(mountNode);

      if ("fonts" in document) {
        await document.fonts.ready;
      }

      await new Promise<void>((resolve) => {
        window.requestAnimationFrame(() => resolve());
      });

      await html2pdf()
        .set({
          margin: [10, 12, 10, 12],
          filename: getPdfFileName(),
          image: { type: "jpeg", quality: 0.98 },
          html2canvas: {
            scale: 2,
            useCORS: true,
            backgroundColor: "#ffffff",
          },
          jsPDF: {
            unit: "mm",
            format: "a4",
            orientation: "portrait",
          },
          pagebreak: {
            mode: ["avoid-all", "css", "legacy"],
            avoid: [
              "h1",
              "h2",
              "h3",
              "blockquote",
              "p",
              "li",
              ".legal-cause-title",
              ".legal-section-title",
            ],
          },
        })
        .from(exportNode)
        .save();
    } catch (error) {
      console.error("PDF export failed", error);
      window.alert("Could not generate the PDF. Please try again.");
    } finally {
      if (mountNode && mountNode.parentNode) {
        mountNode.parentNode.removeChild(mountNode);
      }
      setIsExportingPdf(false);
    }
  };

  const handleDownloadDocx = async () => {
    if (!editor || isExportingDocx) return;

    setIsExportingDocx(true);
    try {
      const { asBlob } = await import("html-docx-js-typescript");
      const docxData = await asBlob(buildExportHtml(), {
        orientation: "portrait",
        margins: {
          top: 1247,
          right: 1247,
          bottom: 1247,
          left: 1474,
        },
      });

      let blob: Blob;
      if (docxData instanceof Blob) {
        blob = docxData;
      } else if (docxData instanceof Uint8Array) {
        const buffer = docxData.buffer.slice(
          docxData.byteOffset,
          docxData.byteOffset + docxData.byteLength,
        ) as ArrayBuffer;
        blob = new Blob([buffer], {
          type: "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        });
      } else {
        blob = new Blob([docxData], {
          type: "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        });
      }
      const url = URL.createObjectURL(blob);
      const anchor = document.createElement("a");
      anchor.href = url;
      anchor.download = getDocxFileName();
      document.body.appendChild(anchor);
      anchor.click();
      anchor.remove();
      URL.revokeObjectURL(url);
    } catch (error) {
      console.error("DOCX export failed", error);
      window.alert("Could not generate the DOCX. Please try again.");
    } finally {
      setIsExportingDocx(false);
    }
  };

  if (!editor) {
    return null;
  }

  return (
    <div className="petition-workspace" ref={exportRootRef}>
      <aside className="petition-left-pane">
        <div className="petition-context-card">
          <p className="petition-side-kicker">Draft Context</p>
          <h3>Prompt Used</h3>
          <p>{promptText}</p>
        </div>
      </aside>

      <section className="petition-editor-pane">
        <div className="petition-intent-bar">
          <div className="petition-intent-main">
            <p className="petition-side-kicker">Intent Snapshot</p>
            <h4 className="petition-intent-title">
              {toTitleCase(petition.intent.petition_type || "General Petition")}
            </h4>
          </div>
          <div className="petition-intent-metrics">
            <span>Facts: {petition.intent.facts.length}</span>
            <span>Reliefs: {petition.intent.relief_sought.length}</span>
            <button
              type="button"
              onClick={handleDownloadPdf}
              className="petition-side-source-btn petition-download-btn"
              disabled={isExportingPdf}
            >
              <FiDownload size={14} />
              {isExportingPdf ? "Generating PDF..." : "Download PDF"}
            </button>
            <button
              type="button"
              onClick={handleDownloadDocx}
              className="petition-side-source-btn petition-download-btn"
              disabled={isExportingDocx}
            >
              <FiDownload size={14} />
              {isExportingDocx ? "Generating DOCX..." : "Download DOCX"}
            </button>
            <button
              type="button"
              onClick={onViewSources}
              className="petition-side-source-btn"
            >
              <FiFileText size={14} />
              View Sources [{petition.citations.length}]
            </button>
          </div>
        </div>

        <div className="petition-toolbar-shell">
          <div className="petition-toolbar-row">
            <select
              title="Select block type"
              value={activeHeading}
              onChange={(e) =>
                setHeading(e.target.value as "paragraph" | "h1" | "h2" | "h3")
              }
              className="petition-toolbar-select"
            >
              <option value="paragraph">Normal text</option>
              <option value="h1">Heading 1</option>
              <option value="h2">Heading 2</option>
              <option value="h3">Heading 3</option>
            </select>

            <button
              type="button"
              onClick={() => editor.chain().focus().toggleBold().run()}
              className="petition-tool-btn"
              aria-label="Bold"
            >
              <FiBold size={15} />
            </button>
            <button
              type="button"
              onClick={() => editor.chain().focus().toggleItalic().run()}
              className="petition-tool-btn"
              aria-label="Italic"
            >
              <FiItalic size={15} />
            </button>
            <button
              type="button"
              onClick={() => editor.chain().focus().toggleUnderline().run()}
              className="petition-tool-btn"
              aria-label="Underline"
            >
              <FiUnderline size={15} />
            </button>
            <button
              type="button"
              onClick={() => editor.chain().focus().toggleStrike().run()}
              className="petition-tool-btn"
              aria-label="Strike through"
            >
              <FaStrikethrough size={15} />
            </button>
            <button
              type="button"
              onClick={() => editor.chain().focus().toggleHighlight().run()}
              className="petition-tool-btn"
              aria-label="Highlight"
            >
              <FaHighlighter size={15} />
            </button>
            <button
              type="button"
              onClick={() => editor.chain().focus().toggleCode().run()}
              className="petition-tool-btn"
              aria-label="Inline code"
            >
              <FiCode size={15} />
            </button>
            <button
              type="button"
              onClick={applyLink}
              className="petition-tool-btn"
              aria-label="Insert link"
            >
              <FiLink size={15} />
            </button>
            <button
              type="button"
              onClick={() => editor.chain().focus().setParagraph().run()}
              className="petition-tool-btn"
              aria-label="Paragraph"
            >
              <FiType size={15} />
            </button>
            <button
              type="button"
              onClick={() => editor.chain().focus().toggleBulletList().run()}
              className="petition-tool-btn"
              aria-label="Bullet list"
            >
              <FiList size={15} />
            </button>
            <button
              type="button"
              onClick={() => editor.chain().focus().toggleOrderedList().run()}
              className="petition-tool-btn"
              aria-label="Ordered list"
            >
              <FaListOl size={15} />
            </button>
            <button
              type="button"
              onClick={() => editor.chain().focus().toggleBlockquote().run()}
              className="petition-tool-btn"
              aria-label="Quote"
            >
              <FaQuoteRight size={15} />
            </button>

            <button
              type="button"
              onClick={() => editor.chain().focus().setTextAlign("left").run()}
              className="petition-tool-btn"
              aria-label="Align left"
            >
              <FiAlignLeft size={15} />
            </button>
            <button
              type="button"
              onClick={() =>
                editor.chain().focus().setTextAlign("center").run()
              }
              className="petition-tool-btn"
              aria-label="Align center"
            >
              <FiAlignCenter size={15} />
            </button>
            <button
              type="button"
              onClick={() => editor.chain().focus().setTextAlign("right").run()}
              className="petition-tool-btn"
              aria-label="Align right"
            >
              <FiAlignRight size={15} />
            </button>
            <button
              type="button"
              onClick={() =>
                editor.chain().focus().setTextAlign("justify").run()
              }
              className="petition-tool-btn"
              aria-label="Justify"
            >
              <FiAlignJustify size={15} />
            </button>

            <button
              type="button"
              onClick={() => editor.chain().focus().undo().run()}
              className="petition-tool-btn"
              aria-label="Undo"
            >
              <FiCornerUpLeft size={15} />
            </button>
            <button
              type="button"
              onClick={() => editor.chain().focus().redo().run()}
              className="petition-tool-btn"
              aria-label="Redo"
            >
              <FiCornerUpRight size={15} />
            </button>
          </div>
        </div>

        <div className="petition-editor-content-shell">
          <EditorContent editor={editor} />
        </div>
      </section>
    </div>
  );
}
