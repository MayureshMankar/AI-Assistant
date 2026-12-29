import React, { useState, useEffect, useRef, useCallback } from 'react';
import { ArrowUp, Check, Copy, Plus, RotateCcw } from 'lucide-react';
import axios from 'axios';

const API_BASE_URL = process.env.REACT_APP_API_URL || 'http://localhost:8000';

const STARTER_PROMPTS = [
  'Explain how to design a rate limiter in Python',
  'Review a SQL query for indexing improvements',
  'Compare REST, GraphQL, and gRPC trade-offs',
];

function generateUUID() {
  return 'xxxxxxxx-xxxx-4xxx-yxxx-xxxxxxxxxxxx'.replace(/[xy]/g, (c) => {
    const r = (Math.random() * 16) | 0;
    const v = c === 'x' ? r : ((r & 0x3) | 0x8);
    return v.toString(16);
  });
}

// Render inline markdown (**bold**, *italic*, `code`) safely as React nodes
function renderInline(text, keyPrefix) {
  const parts = [];
  const regex = /(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)/g;
  let lastIndex = 0;
  let match;
  let idx = 0;

  while ((match = regex.exec(text)) !== null) {
    if (match.index > lastIndex) {
      parts.push(text.slice(lastIndex, match.index));
    }
    const token = match[0];
    const key = `${keyPrefix}-${idx++}`;
    if (token.startsWith('**') && token.endsWith('**')) {
      parts.push(
        <strong key={key} className="font-semibold text-neutral-100">
          {token.slice(2, -2)}
        </strong>
      );
    } else if (token.startsWith('*') && token.endsWith('*')) {
      parts.push(
        <em key={key} className="italic text-neutral-200">
          {token.slice(1, -1)}
        </em>
      );
    } else if (token.startsWith('`') && token.endsWith('`')) {
      parts.push(
        <code
          key={key}
          className="font-mono text-[13px] bg-neutral-800/90 text-neutral-100 px-1.5 py-0.5 rounded border border-neutral-700/60"
        >
          {token.slice(1, -1)}
        </code>
      );
    }
    lastIndex = match.index + token.length;
  }

  if (lastIndex < text.length) {
    parts.push(text.slice(lastIndex));
  }
  return parts;
}

const CodeBlock = ({ language, code }) => {
  const [copied, setCopied] = useState(false);

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(code);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      // Ignore clipboard failures in restricted contexts
    }
  };

  return (
    <div className="my-4 rounded-lg border border-neutral-800 bg-[#121212] overflow-hidden">
      <div className="flex items-center justify-between px-3.5 py-2 border-b border-neutral-800/80 bg-[#161616]">
        <span className="text-[11px] font-mono uppercase tracking-wider text-neutral-400">
          {language || 'code'}
        </span>
        <button
          type="button"
          onClick={handleCopy}
          className="inline-flex items-center gap-1.5 text-[11px] text-neutral-400 hover:text-neutral-100 transition-colors"
        >
          {copied ? <Check className="w-3.5 h-3.5" /> : <Copy className="w-3.5 h-3.5" />}
          <span>{copied ? 'Copied' : 'Copy'}</span>
        </button>
      </div>
      <pre className="p-4 overflow-x-auto text-[13px] leading-relaxed font-mono text-neutral-200">
        <code>{code}</code>
      </pre>
    </div>
  );
};

// Render markdown text blocks (headings, lists, paragraphs)
function renderTextBlock(text, blockKey) {
  const lines = text.split('\n');
  const elements = [];
  let i = 0;

  while (i < lines.length) {
    const line = lines[i];
    const trimmed = line.trim();

    if (!trimmed) {
      i++;
      continue;
    }

    const headingMatch = trimmed.match(/^(#{1,4})\s+(.+)$/);
    if (headingMatch) {
      const level = headingMatch[1].length;
      const content = headingMatch[2];
      const cls =
        level === 1
          ? 'text-lg font-semibold text-neutral-100 mt-5 mb-2'
          : level === 2
          ? 'text-base font-semibold text-neutral-100 mt-4 mb-2'
          : 'text-[15px] font-semibold text-neutral-200 mt-3 mb-1.5';
      elements.push(
        <div key={`${blockKey}-h-${i}`} className={cls}>
          {renderInline(content, `${blockKey}-h-${i}`)}
        </div>
      );
      i++;
      continue;
    }

    if (/^[-*]\s+/.test(trimmed)) {
      const listStart = i;
      const items = [];
      while (i < lines.length && /^[-*]\s+/.test(lines[i].trim())) {
        items.push(lines[i].trim().replace(/^[-*]\s+/, ''));
        i++;
      }
      elements.push(
        <ul key={`${blockKey}-ul-${listStart}`} className="my-2.5 ml-5 list-disc space-y-1.5 text-neutral-200">
          {items.map((item, idx) => (
            <li key={idx} className="leading-relaxed">
              {renderInline(item, `${blockKey}-ul-${listStart}-${idx}`)}
            </li>
          ))}
        </ul>
      );
      continue;
    }

    if (/^\d+\.\s+/.test(trimmed)) {
      const listStart = i;
      const items = [];
      while (i < lines.length && /^\d+\.\s+/.test(lines[i].trim())) {
        items.push(lines[i].trim().replace(/^\d+\.\s+/, ''));
        i++;
      }
      elements.push(
        <ol key={`${blockKey}-ol-${listStart}`} className="my-2.5 ml-5 list-decimal space-y-1.5 text-neutral-200">
          {items.map((item, idx) => (
            <li key={idx} className="leading-relaxed">
              {renderInline(item, `${blockKey}-ol-${listStart}-${idx}`)}
            </li>
          ))}
        </ol>
      );
      continue;
    }

    const paraLines = [];
    while (
      i < lines.length &&
      lines[i].trim() !== '' &&
      !/^(#{1,4})\s+/.test(lines[i].trim()) &&
      !/^[-*]\s+/.test(lines[i].trim()) &&
      !/^\d+\.\s+/.test(lines[i].trim())
    ) {
      paraLines.push(lines[i]);
      i++;
    }
    elements.push(
      <p key={`${blockKey}-p-${i}`} className="my-2 leading-7 text-neutral-200 whitespace-pre-wrap">
        {renderInline(paraLines.join('\n'), `${blockKey}-p-${i}`)}
      </p>
    );
  }

  return elements;
}

const MarkdownContent = ({ content }) => {
  const parts = [];
  const regex = /```(\w+)?\n([\s\S]*?)```/g;
  let lastIndex = 0;
  let match;
  let idx = 0;

  while ((match = regex.exec(content)) !== null) {
    if (match.index > lastIndex) {
      parts.push(
        <React.Fragment key={`t-${idx}`}>
          {renderTextBlock(content.slice(lastIndex, match.index), `t-${idx}`)}
        </React.Fragment>
      );
    }
    parts.push(
      <CodeBlock
        key={`c-${idx}`}
        language={match[1]}
        code={match[2].replace(/\n$/, '')}
      />
    );
    lastIndex = match.index + match[0].length;
    idx++;
  }

  if (lastIndex < content.length) {
    parts.push(
      <React.Fragment key={`t-end`}>
        {renderTextBlock(content.slice(lastIndex), 't-end')}
      </React.Fragment>
    );
  }

  return <div className="text-[15px]">{parts}</div>;
};

const MessageItem = ({ message, onRegenerate, isLoading }) => {
  const [copied, setCopied] = useState(false);

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(message.content);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      // Ignore clipboard failures
    }
  };

  if (message.role === 'user') {
    return (
      <div className="flex justify-end">
        <div className="max-w-[82%] rounded-2xl bg-[#1c1c1c] border border-neutral-800 px-4 py-2.5 text-[15px] leading-relaxed text-neutral-100 whitespace-pre-wrap break-words">
          {message.content}
        </div>
      </div>
    );
  }

  if (message.role === 'error') {
    return (
      <div className="text-[14px] text-red-400/90 border border-red-900/50 bg-red-950/20 rounded-xl px-4 py-3">
        {message.content}
      </div>
    );
  }

  return (
    <div className="group">
      <div className="min-w-0">
        <MarkdownContent content={message.content} />
      </div>
      <div className="mt-2 flex items-center gap-3 opacity-0 group-hover:opacity-100 transition-opacity">
        <button
          type="button"
          onClick={handleCopy}
          className="inline-flex items-center gap-1 text-xs text-neutral-500 hover:text-neutral-200 transition-colors"
        >
          {copied ? <Check className="w-3.5 h-3.5" /> : <Copy className="w-3.5 h-3.5" />}
          <span>{copied ? 'Copied' : 'Copy'}</span>
        </button>
        <button
          type="button"
          onClick={() => onRegenerate(message)}
          disabled={isLoading}
          className="inline-flex items-center gap-1 text-xs text-neutral-500 hover:text-neutral-200 disabled:opacity-40 transition-colors"
        >
          <RotateCcw className="w-3.5 h-3.5" />
          <span>Retry</span>
        </button>
      </div>
    </div>
  );
};

export default function App() {
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState('');
  const [isLoading, setIsLoading] = useState(false);
  const [sessionId, setSessionId] = useState(() => {
    const existing = localStorage.getItem('sessionId');
    const uuidRegex = /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i;
    if (existing && uuidRegex.test(existing)) return existing;
    const fresh = generateUUID();
    localStorage.setItem('sessionId', fresh);
    return fresh;
  });

  const endRef = useRef(null);
  const textareaRef = useRef(null);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, isLoading]);

  useEffect(() => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = 'auto';
    el.style.height = `${Math.min(el.scrollHeight, 180)}px`;
  }, [input]);

  const sendPrompt = useCallback(
    async (text, options = {}) => {
      const prompt = text.trim();
      if (!prompt || isLoading) return;

      const history = (options.historyOverride ?? messages)
        .filter((m) => m.role === 'user' || m.role === 'assistant')
        .slice(-10)
        .map((m) => ({ role: m.role, content: m.content }));

      setIsLoading(true);
      if (!options.replaceId) {
        setInput('');
        setMessages((prev) => [
          ...prev,
          { id: generateUUID(), role: 'user', content: prompt },
        ]);
      }

      try {
        const res = await axios.post(
          `${API_BASE_URL}/api/chat`,
          {
            message: prompt,
            model: 'auto',
            session_id: sessionId,
            context: { conversation_history: history },
            temperature: options.replaceId ? 0.8 : 0.7,
            max_tokens: 4000,
          },
          { timeout: 60000 }
        );

        const reply = res.data?.response || 'No response received.';
        if (options.replaceId) {
          setMessages((prev) =>
            prev.map((m) => (m.id === options.replaceId ? { ...m, content: reply } : m))
          );
        } else {
          setMessages((prev) => [
            ...prev,
            { id: generateUUID(), role: 'assistant', content: reply },
          ]);
        }
      } catch (err) {
        const isNetwork = err.message === 'Network Error' || err.code === 'ERR_NETWORK';
        const errorText = isNetwork
          ? 'Unable to reach the server. If it is waking up from sleep, please try again in a few seconds.'
          : err.response?.data?.detail || err.message || 'Request failed.';

        if (!options.replaceId) {
          setMessages((prev) => [
            ...prev,
            { id: generateUUID(), role: 'error', content: errorText },
          ]);
        }
      } finally {
        setIsLoading(false);
      }
    },
    [isLoading, messages, sessionId]
  );

  const handleRegenerate = (targetMsg) => {
    const idx = messages.findIndex((m) => m.id === targetMsg.id);
    if (idx <= 0) return;
    const prevUser = [...messages.slice(0, idx)].reverse().find((m) => m.role === 'user');
    if (!prevUser) return;
    const priorHistory = messages.slice(0, idx - 1);
    sendPrompt(prevUser.content, { replaceId: targetMsg.id, historyOverride: priorHistory });
  };

  const handleNewChat = () => {
    const fresh = generateUUID();
    localStorage.setItem('sessionId', fresh);
    setSessionId(fresh);
    setMessages([]);
    setInput('');
    textareaRef.current?.focus();
  };

  const handleKeyDown = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      sendPrompt(input);
    }
  };

  return (
    <div className="flex flex-col h-screen bg-[#0a0a0a] text-neutral-100">
      {/* Minimal Top Bar */}
      <header className="shrink-0 h-14 border-b border-neutral-800/80 bg-[#0a0a0a]/90 backdrop-blur">
        <div className="max-w-3xl mx-auto h-full px-4 flex items-center justify-between">
          <span className="text-sm font-medium tracking-tight text-neutral-100">
            AI Assistant
          </span>
          <button
            type="button"
            onClick={handleNewChat}
            className="inline-flex items-center gap-1.5 text-xs font-medium text-neutral-300 hover:text-white px-2.5 py-1.5 rounded-lg border border-neutral-800 hover:border-neutral-700 hover:bg-neutral-900 transition-colors"
          >
            <Plus className="w-3.5 h-3.5" />
            <span>New chat</span>
          </button>
        </div>
      </header>

      {/* Conversation Area */}
      <main className="flex-1 overflow-y-auto">
        <div className="max-w-3xl mx-auto px-4 py-8 min-h-full flex flex-col">
          {messages.length === 0 ? (
            <div className="flex-1 flex flex-col items-center justify-center text-center py-12">
              <h1 className="text-2xl font-medium tracking-tight text-neutral-100">
                How can I help?
              </h1>
              <div className="mt-8 grid gap-2 w-full max-w-md">
                {STARTER_PROMPTS.map((prompt) => (
                  <button
                    key={prompt}
                    type="button"
                    onClick={() => sendPrompt(prompt)}
                    className="text-left text-sm text-neutral-300 hover:text-neutral-100 px-4 py-2.5 rounded-xl border border-neutral-800 hover:border-neutral-700 hover:bg-[#141414] transition-colors"
                  >
                    {prompt}
                  </button>
                ))}
              </div>
            </div>
          ) : (
            <div className="space-y-6 pb-4">
              {messages.map((message) => (
                <MessageItem
                  key={message.id}
                  message={message}
                  onRegenerate={handleRegenerate}
                  isLoading={isLoading}
                />
              ))}

              {isLoading && (
                <div className="flex items-center gap-2.5 text-sm text-neutral-500">
                  <span className="w-2 h-2 rounded-full bg-neutral-400 animate-pulse" />
                  <span>Thinking...</span>
                </div>
              )}

              <div ref={endRef} />
            </div>
          )}
        </div>
      </main>

      {/* Minimal Composer */}
      <footer className="shrink-0 bg-[#0a0a0a] pt-2 pb-5 px-4">
        <div className="max-w-3xl mx-auto">
          <div className="relative flex items-end rounded-2xl border border-neutral-800 bg-[#141414] focus-within:border-neutral-600 transition-colors">
            <textarea
              ref={textareaRef}
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={handleKeyDown}
              placeholder="Message AI Assistant..."
              rows={1}
              className="flex-1 bg-transparent resize-none px-4 py-3.5 text-[15px] text-neutral-100 placeholder-neutral-500 focus:outline-none max-h-[180px]"
            />
            <button
              type="button"
              onClick={() => sendPrompt(input)}
              disabled={isLoading || !input.trim()}
              aria-label="Send message"
              className="m-2 p-2 rounded-xl bg-neutral-100 text-neutral-950 hover:bg-white disabled:bg-neutral-800 disabled:text-neutral-500 disabled:cursor-not-allowed transition-colors"
            >
              <ArrowUp className="w-4 h-4" />
            </button>
          </div>
        </div>
      </footer>
    </div>
  );
}
