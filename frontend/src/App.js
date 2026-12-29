import React, { useState, useEffect, useRef, useCallback } from 'react';
import { 
  Send, Code, Play, Bug, Terminal, Brain, Zap, Eye, FileCode, Settings, 
  Upload, Download, Save, FolderOpen, RefreshCw, AlertCircle, CheckCircle, 
  Copy, Trash2, Plus, Monitor, Search, MessageSquare, Edit3, Wand2, 
  FileText, ArrowRight, X, ChevronDown, ChevronUp, Maximize2, Minimize2,
  Sidebar, Menu, Activity, GitBranch, Package, Database, Globe, Users,
  Star, Sparkles, Zap as Lightning, Bot, User, Clock, Code2
} from 'lucide-react';
import axios from 'axios';

const API_BASE_URL = process.env.REACT_APP_API_URL || 'http://localhost:8000';

// Fallback free models (dynamically replaced by live list from GET /api/models)
const FREE_MODELS = [
  {
    id: 'gemini/gemini-3-flash-preview',
    name: 'Gemini 3 Flash',
    type: 'multimodal',
    context: '1M tokens',
    description: 'Google AI Studio: Gemini 3 Flash Preview (fast, free tier)',
    badge: 'Recommended'
  },
  {
    id: 'gemini/gemini-flash-lite-latest',
    name: 'Gemini Flash-Lite',
    type: 'general',
    context: '1M tokens',
    description: 'Google AI Studio: Gemini Flash-Lite Latest (ultra fast, free tier)',
    badge: 'Fast'
  },
  {
    id: 'gemini/gemini-3.1-pro-preview',
    name: 'Gemini 3.1 Pro',
    type: 'reasoning',
    context: '1M tokens',
    description: 'Google AI Studio: Gemini 3.1 Pro Preview (reasoning)',
    badge: 'Reasoning'
  },
  {
    id: 'google/gemma-4-31b-it:free',
    name: 'Gemma 4 31B IT',
    type: 'general',
    context: '262K tokens',
    description: 'Google: Gemma 4 31B IT (free)',
    badge: 'Free'
  },
  {
    id: 'z-ai/glm-5.3:free',
    name: 'GLM 5.3',
    type: 'reasoning',
    context: '1M tokens',
    description: 'Z.AI: GLM 5.3 (free)',
    badge: 'Reasoning'
  },
  {
    id: 'nvidia/nemotron-3-ultra-550b-a55b:free',
    name: 'Nemotron 3 Ultra 550B',
    type: 'reasoning',
    context: '1M tokens',
    description: 'NVIDIA: Nemotron 3 Ultra 550B (free)',
    badge: 'Reasoning'
  },
  {
    id: 'nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free',
    name: 'Nemotron 3 Nano Omni 30B',
    type: 'reasoning',
    context: '256K tokens',
    description: 'NVIDIA: Nemotron 3 Nano Omni 30B Reasoning (free)',
    badge: 'Reasoning'
  },
  {
    id: 'google/gemma-4-26b-a4b-it:free',
    name: 'Gemma 4 26B A4B IT',
    type: 'general',
    context: '262K tokens',
    description: 'Google: Gemma 4 26B A4B IT (free)',
    badge: 'Fast'
  },
  {
    id: 'nvidia/nemotron-3.5-lightning:free',
    name: 'Nemotron 3.5 Lightning',
    type: 'general',
    context: '1M tokens',
    description: 'NVIDIA: Nemotron 3.5 Lightning (free)',
    badge: 'Fast'
  }
];

const formatContextLength = (tokens) => {
  if (!tokens) return 'Unknown ctx';
  if (tokens >= 1000000) return `${Math.round(tokens / 100000) / 10}M tokens`;
  if (tokens >= 1000) return `${Math.round(tokens / 1000)}K tokens`;
  return `${tokens} tokens`;
};

// Language detection patterns
const LANGUAGE_PATTERNS = {
  python: [/def\s+\w+/, /import\s+\w+/, /from\s+\w+\s+import/, /class\s+\w+/, /#.*python/i],
  javascript: [/function\s+\w+/, /const\s+\w+/, /let\s+\w+/, /var\s+\w+/, /=>\s*{/, /console\.log/],
  typescript: [/interface\s+\w+/, /type\s+\w+/, /:\s*string/, /:\s*number/, /:\s*boolean/],
  java: [/public\s+class/, /public\s+static\s+void\s+main/, /System\.out\.println/, /import\s+java\./],
  cpp: [/#include\s*</, /using\s+namespace/, /int\s+main/, /cout\s*<</, /std::/],
  c: [/#include\s*</, /int\s+main/, /printf\s*\(/, /scanf\s*\(/],
  go: [/package\s+main/, /func\s+main/, /import\s+\(/, /fmt\.Print/],
  rust: [/fn\s+main/, /let\s+mut/, /use\s+std::/, /println!/],
  php: [/<\?php/, /echo\s+/, /\$\w+/, /function\s+\w+/],
  ruby: [/def\s+\w+/, /puts\s+/, /class\s+\w+/, /require\s+/],
  bash: [/#!\/bin\/bash/, /echo\s+/, /if\s+\[/, /for\s+\w+\s+in/],
  html: [/<html/, /<head/, /<body/, /<div/, /<script/],
  css: [/\.\w+\s*{/, /#\w+\s*{/, /@media/, /font-family:/],
  sql: [/SELECT\s+/, /FROM\s+/, /WHERE\s+/, /INSERT\s+INTO/, /CREATE\s+TABLE/i],
  json: [/{\s*"/, /\[\s*{/, /":\s*"/],
  yaml: [/---/, /:\s*$/, /^\s*-\s+/],
  markdown: [/^#\s+/, /^\*\s+/, /\[.*\]\(.*\)/, /```/]
};

// Auto-detect language from code
const detectLanguage = (code) => {
  if (!code || code.trim().length < 10) return 'text';
  
  const lines = code.split('\n').slice(0, 10);
  const scores = {};
  
  for (const [lang, patterns] of Object.entries(LANGUAGE_PATTERNS)) {
    scores[lang] = 0;
    for (const pattern of patterns) {
      for (const line of lines) {
        if (pattern.test(line)) {
          scores[lang] += 1;
        }
      }
    }
  }
  
  const maxScore = Math.max(...Object.values(scores));
  const detectedLang = Object.keys(scores).find(lang => scores[lang] === maxScore);
  
  return maxScore > 0 ? detectedLang : 'text';
};

// Enhanced Message Component
const ChatMessage = ({ message, onCopy, onApplyCode, onRegenerate }) => {
  const isUser = message.type === 'user';
  const isSystem = message.type === 'system';
  const [isCodeExpanded, setIsCodeExpanded] = useState(true);

  const extractCodeBlocks = (content) => {
    const codeBlockRegex = /```(\w+)?\n([\s\S]*?)\n```/g;
    const blocks = [];
    let match;
    
    while ((match = codeBlockRegex.exec(content)) !== null) {
      blocks.push({
        language: match[1] || detectLanguage(match[2]),
        code: match[2]
      });
    }
    
    return blocks;
  };

  const renderContent = () => {
    const codeBlocks = extractCodeBlocks(message.content);
    
    if (codeBlocks.length === 0) {
      return (
        <div className="text-gray-100 whitespace-pre-wrap leading-relaxed text-[15px]">
          {message.content}
        </div>
      );
    }
    
    let lastIndex = 0;
    const parts = [];
    
    codeBlocks.forEach((block, index) => {
      const blockStart = message.content.indexOf('```', lastIndex);
      const blockEnd = message.content.indexOf('```', blockStart + 3) + 3;
      
      // Add text before code block
      if (blockStart > lastIndex) {
        const textContent = message.content.substring(lastIndex, blockStart).trim();
        if (textContent) {
          parts.push(
            <div key={`text-${index}`} className="text-gray-100 whitespace-pre-wrap leading-relaxed text-[15px] mb-6">
              {textContent}
            </div>
          );
        }
      }
      
      // Add code block
      parts.push(
        <div key={`code-${index}`} className="mb-6 border border-gray-600 rounded-lg overflow-hidden">
          <div className="flex items-center justify-between bg-gray-700 px-4 py-3">
            <div className="flex items-center space-x-3">
              <Code2 className="w-4 h-4 text-blue-400" />
              <span className="text-sm font-medium text-gray-200 capitalize">
                {block.language}
              </span>
              <span className="text-xs bg-blue-500/20 text-blue-300 px-2 py-1 rounded">
                {block.code.split('\n').length} lines
              </span>
            </div>
            <div className="flex items-center space-x-2">
              <button
                onClick={() => onCopy(block.code)}
                className="flex items-center space-x-1 px-3 py-1.5 text-xs bg-gray-600 hover:bg-gray-500 text-white rounded transition-colors"
                title="Copy code"
              >
                <Copy className="w-3 h-3" />
                <span>Copy</span>
              </button>
              <button
                onClick={() => onApplyCode(block.code, block.language)}
                className="flex items-center space-x-1 px-3 py-1.5 text-xs bg-blue-600 hover:bg-blue-500 text-white rounded transition-colors"
                title="Apply to editor"
              >
                <ArrowRight className="w-3 h-3" />
                <span>Apply</span>
              </button>
            </div>
          </div>
          <div className="bg-gray-900 p-4 overflow-x-auto">
            <pre className="text-sm text-gray-100 leading-6 font-mono">{block.code}</pre>
          </div>
        </div>
      );
      
      lastIndex = blockEnd;
    });
    
    // Add remaining text
    if (lastIndex < message.content.length) {
      const remainingText = message.content.substring(lastIndex).trim();
      if (remainingText) {
        parts.push(
          <div key="text-final" className="text-gray-100 whitespace-pre-wrap leading-relaxed text-[15px]">
            {remainingText}
          </div>
        );
      }
    }
    
    return parts;
  };

  return (
    <div className={`flex ${isUser ? 'justify-end' : 'justify-start'} mb-8 animate-fadeIn`}>
      <div className={`max-w-4xl w-full ${
        isUser ? 'bg-gradient-to-r from-blue-600 to-blue-700' : 
        isSystem ? 'bg-gray-700/50 border border-gray-600' :
        'bg-gray-800/80 border border-gray-600 backdrop-blur-sm'
      } rounded-xl shadow-xl`}>
        
        {/* Message Header */}
        <div className="flex items-center justify-between p-5 border-b border-gray-600/50">
          <div className="flex items-center space-x-3">
            <div className={`w-8 h-8 rounded-lg flex items-center justify-center ${
              isUser ? 'bg-white/20' :
              isSystem ? 'bg-gray-600' :
              'bg-gradient-to-r from-purple-500 to-blue-500'
            }`}>
              {isUser ? (
                <User className="w-4 h-4 text-white" />
              ) : isSystem ? (
                <Settings className="w-4 h-4 text-gray-300" />
              ) : (
                <Bot className="w-4 h-4 text-white" />
              )}
            </div>
            
            <div>
              <div className="flex items-center space-x-2">
                <span className="font-semibold text-white">
                  {isUser ? 'You' : isSystem ? 'System' : 'AI Assistant'}
                </span>
                {message.model && (
                  <span className="text-xs bg-purple-500/30 text-purple-200 px-2 py-1 rounded-full">
                    {FREE_MODELS.find(m => m.id === message.model)?.name || 'AI'}
                  </span>
                )}
              </div>
              <div className="flex items-center space-x-2 text-xs text-gray-400 mt-1">
                <Clock className="w-3 h-3" />
                <span>{message.timestamp}</span>
              </div>
            </div>
          </div>
          
          {!isUser && !isSystem && (
            <div className="flex items-center space-x-2">
              <button
                onClick={() => onRegenerate(message)}
                className="p-2 hover:bg-gray-600/50 rounded-lg transition-colors group"
                title="Regenerate response"
              >
                <RefreshCw className="w-4 h-4 text-gray-400 group-hover:text-white" />
              </button>
            </div>
          )}
        </div>
        
        {/* Message Content */}
        <div className="p-5">
          {renderContent()}
        </div>
      </div>
    </div>
  );
};

// Model Selector Component
const ModelSelector = ({ models, selectedModel, onModelChange }) => {
  const [isOpen, setIsOpen] = useState(false);
  const currentModel = models.find(m => m.id === selectedModel) || models[0];

  return (
    <div className="relative">
      <button
        onClick={() => setIsOpen(!isOpen)}
        className="flex items-center space-x-3 w-full p-3 bg-gray-700/50 hover:bg-gray-700 rounded-lg transition-colors border border-gray-600"
      >
        <div className="w-8 h-8 bg-gradient-to-r from-purple-500 to-blue-500 rounded-lg flex items-center justify-center">
          <Brain className="w-4 h-4 text-white" />
        </div>
        <div className="flex-1 text-left">
          <div className="text-sm font-medium text-white">{currentModel?.name}</div>
          <div className="text-xs text-gray-400">{currentModel?.description}</div>
        </div>
        <ChevronDown className={`w-4 h-4 text-gray-400 transition-transform ${isOpen ? 'rotate-180' : ''}`} />
      </button>

      {isOpen && (
        <div className="absolute top-full left-0 right-0 mt-2 bg-gray-800 border border-gray-600 rounded-lg shadow-2xl z-50 max-h-80 overflow-y-auto">
          {models.map(model => (
            <button
              key={model.id}
              onClick={() => {
                onModelChange(model.id);
                setIsOpen(false);
              }}
              className={`w-full p-4 text-left hover:bg-gray-700 transition-colors border-b border-gray-700 last:border-b-0 ${
                selectedModel === model.id ? 'bg-gray-700' : ''
              }`}
            >
              <div className="flex items-center justify-between">
                <div>
                  <div className="text-sm font-medium text-white flex items-center space-x-2">
                    <span>{model.name}</span>
                    {model.badge && (
                      <span className={`text-xs px-2 py-1 rounded-full ${
                        model.badge === 'Recommended' ? 'bg-green-500/20 text-green-300' :
                        model.badge === 'Coding Expert' ? 'bg-blue-500/20 text-blue-300' :
                        model.badge === 'Reasoning' ? 'bg-purple-500/20 text-purple-300' :
                        'bg-gray-500/20 text-gray-300'
                      }`}>
                        {model.badge}
                      </span>
                    )}
                  </div>
                  <div className="text-xs text-gray-400 mt-1">{model.description}</div>
                  <div className="text-xs text-gray-500 mt-1">
                    {model.context} • {model.type}
                  </div>
                </div>
              </div>
            </button>
          ))}
        </div>
      )}
    </div>
  );
};

// Main Professional Chat Interface
const ProfessionalChatInterface = () => {
  // Core state
  const [models, setModels] = useState(FREE_MODELS);
  const [selectedModel, setSelectedModel] = useState(FREE_MODELS[0].id);
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState('');
  const [isLoading, setIsLoading] = useState(false);
  const [conversationContext, setConversationContext] = useState([]);
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);

  // Fetch live free models from backend so retired OpenRouter models never break the UI
  useEffect(() => {
    let cancelled = false;
    const loadModels = async () => {
      try {
        const res = await axios.get(`${API_BASE_URL}/api/models`, { timeout: 15000 });
        const live = res.data?.models;
        if (!cancelled && Array.isArray(live) && live.length > 0) {
          const normalized = live.map((m, idx) => ({
            id: m.id,
            name: m.name || m.id,
            type: m.type || 'general',
            context: formatContextLength(m.max_tokens),
            description: m.description || `${m.name || m.id} (free)`,
            badge: idx === 0 ? 'Recommended' : (m.type === 'reasoning' ? 'Reasoning' : 'Free')
          }));
          setModels(normalized);
          setSelectedModel(prev => (normalized.some(m => m.id === prev) ? prev : normalized[0].id));
        }
      } catch (err) {
        console.warn('Could not load live models from backend, using fallback list:', err?.message);
      }
    };
    loadModels();
    return () => { cancelled = true; };
  }, []);

  // Session ID state
  const [sessionId, setSessionId] = useState(() => {
    let id = localStorage.getItem('sessionId');
    const uuidRegex = /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i;
    if (!id || !uuidRegex.test(id)) {
      id = generateUUID();
      localStorage.setItem('sessionId', id);
    }
    return id;
  });

  // Refs
  const messagesEndRef = useRef(null);
  const textareaRef = useRef(null);

  // Auto-resize textarea
  const adjustTextareaHeight = () => {
    if (textareaRef.current) {
      textareaRef.current.style.height = 'auto';
      textareaRef.current.style.height = Math.min(textareaRef.current.scrollHeight, 200) + 'px';
    }
  };

  useEffect(() => {
    adjustTextareaHeight();
  }, [input]);

  // Scroll to bottom of messages
  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages]);

  // Initialize with welcome message
  useEffect(() => {
    addMessage(
      `# 🚀 Welcome to Professional AI Coding Assistant

I'm your advanced AI coding companion, ready to help you with:

## 🎯 **Core Capabilities**
• **Advanced Code Analysis** - Deep code review and optimization
• **Multi-Language Programming** - Support for 20+ programming languages
• **Architecture Design** - System design and best practices
• **Debugging & Troubleshooting** - Find and fix issues quickly
• **Code Generation** - Write clean, efficient code from descriptions
• **Technical Documentation** - Generate comprehensive docs

## ⚡ **Features**
• **Context-Aware** - I remember our conversation for better assistance
• **Real-time Language Detection** - Automatic syntax highlighting
• **Code Execution Guidance** - Step-by-step implementation help
• **Performance Optimization** - Speed and efficiency improvements

## 🔧 **Quick Commands**
\`\`\`
/review [code]    - Comprehensive code review
/optimize [code]  - Performance optimization
/explain [code]   - Detailed code explanation
/debug [error]    - Debugging assistance
\`\`\`

**Ready to build something amazing?** Share your code, describe your project, or ask any programming question!`,
      'assistant',
      { model: selectedModel }
    );
  }, []);

  // Add message with context management
  const addMessage = useCallback((content, type = 'user', metadata = {}) => {
    const message = {
      id: Date.now() + Math.random(),
      content,
      type,
      timestamp: new Date().toLocaleTimeString(),
      ...metadata
    };
    
    setMessages(prev => [...prev, message]);
    
    if (type === 'user' || type === 'assistant') {
      setConversationContext(prev => [
        ...prev,
        {
          role: type === 'user' ? 'user' : 'assistant',
          content: content
        }
      ].slice(-20));
    }
    
    return message;
  }, []);

  // Enhanced message sending
  const handleSendMessage = async () => {
    if (!input.trim() || isLoading) return;

    const userMessage = input.trim();
    setInput('');
    setIsLoading(true);

    try {
      addMessage(userMessage, 'user');

      const contextMessages = [
        {
          role: "system",
          content: `You are a professional AI coding assistant with expertise in software development, architecture, and best practices. You provide detailed, accurate, and actionable coding assistance.

Current session context:
- Model: ${models.find(m => m.id === selectedModel)?.name || selectedModel}
- Session: ${sessionId}
- Conversation length: ${conversationContext.length} messages

Guidelines:
- Provide comprehensive, professional responses
- Use markdown formatting for better readability
- Include code examples with proper syntax highlighting
- Explain your reasoning and approach
- Suggest best practices and optimizations
- Be thorough but concise
- Maintain conversation context for follow-up questions`
        },
        ...conversationContext.slice(-10),
        {
          role: "user",
          content: userMessage
        }
      ];

      const response = await axios.post(`${API_BASE_URL}/api/chat`, {
        message: userMessage,
        model: selectedModel,
        session_id: sessionId,
        context: {
          conversation_history: contextMessages,
          mode: 'professional'
        },
        temperature: 0.7,
        max_tokens: 4000
      });

      addMessage(response.data.response, 'assistant', {
        model: response.data.model_used || selectedModel,
        session_id: response.data.session_id || sessionId
      });

    } catch (error) {
      console.error('Error:', error);
      const isNetwork = error.message === 'Network Error' || error.code === 'ERR_NETWORK';
      const errorMessage = isNetwork
        ? 'Could not reach the backend server. If hosted on a free tier (Render/Koyeb), it may still be waking up — wait ~30 seconds and try again.'
        : (error.response?.data?.detail || error.message || 'Connection error occurred');
      addMessage(`🚨 **Error**: ${errorMessage}`, 'system');
    } finally {
      setIsLoading(false);
    }
  };

  // Utility functions
  const handleCopyCode = async (code) => {
    try {
      await navigator.clipboard.writeText(code);
      addMessage('✅ **Code copied to clipboard!**', 'system');
    } catch (error) {
      console.error('Failed to copy:', error);
    }
  };

  const handleApplyCode = (code, language) => {
    addMessage(`✅ **Code applied** (${language})\n\`\`\`${language}\n${code.substring(0, 100)}...\n\`\`\``, 'system');
  };

  const handleRegenerate = async (message) => {
    if (isLoading) return;
    
    const messageIndex = messages.findIndex(m => m.id === message.id);
    const userMessage = messages[messageIndex - 1];
    
    if (userMessage && userMessage.type === 'user') {
      setIsLoading(true);
      try {
        const response = await axios.post(`${API_BASE_URL}/api/chat`, {
          message: userMessage.content,
          model: selectedModel,
          session_id: sessionId,
          context: {
            conversation_history: conversationContext.slice(-10),
            regenerate: true
          },
          temperature: 0.8,
          max_tokens: 4000
        });

        setMessages(prev => prev.map(m => 
          m.id === message.id 
            ? { ...m, content: response.data.response, timestamp: new Date().toLocaleTimeString() }
            : m
        ));

      } catch (error) {
        console.error('Error regenerating:', error);
      } finally {
        setIsLoading(false);
      }
    }
  };

  const handleKeyDown = (e) => {
    if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) {
      e.preventDefault();
      handleSendMessage();
    }
  };

  const clearChat = () => {
    setMessages([]);
    setConversationContext([]);
    addMessage(
      `🔄 **Chat Cleared**\n\nStarting fresh! What would you like to work on?`,
      'system'
    );
  };

  return (
    <div className="h-screen bg-gradient-to-br from-gray-900 via-gray-800 to-gray-900 text-white flex overflow-hidden">
      
      {/* Sidebar */}
      <div className={`${sidebarCollapsed ? 'w-16' : 'w-80'} bg-gray-800/50 backdrop-blur-sm border-r border-gray-700 transition-all duration-300 flex flex-col`}>
        
        {/* Sidebar Header */}
        <div className="p-4 border-b border-gray-700">
          <div className="flex items-center justify-between">
            {!sidebarCollapsed && (
              <div>
                <h1 className="text-lg font-bold bg-gradient-to-r from-blue-400 to-purple-400 bg-clip-text text-transparent">
                  AI Assistant
                </h1>
                <p className="text-xs text-gray-400">Professional Coding Help</p>
              </div>
            )}
            <button
              onClick={() => setSidebarCollapsed(!sidebarCollapsed)}
              className="p-2 hover:bg-gray-700 rounded-lg transition-colors"
            >
              <Menu className="w-5 h-5" />
            </button>
          </div>
        </div>

        {!sidebarCollapsed && (
          <>
            {/* Model Selector */}
            <div className="p-4">
              <div className="text-xs text-gray-400 mb-3 font-medium">AI MODEL</div>
              <ModelSelector
                models={models}
                selectedModel={selectedModel}
                onModelChange={setSelectedModel}
              />
            </div>

            {/* Stats */}
            <div className="p-4 border-t border-gray-700">
              <div className="text-xs text-gray-400 mb-3 font-medium">SESSION INFO</div>
              <div className="space-y-3">
                <div className="flex items-center justify-between text-sm">
                  <span className="text-gray-300">Messages</span>
                  <span className="text-blue-400 font-medium">{messages.length}</span>
                </div>
                <div className="flex items-center justify-between text-sm">
                  <span className="text-gray-300">Context</span>
                  <span className="text-purple-400 font-medium">{conversationContext.length}</span>
                </div>
                <div className="flex items-center justify-between text-sm">
                  <span className="text-gray-300">Session</span>
                  <span className="text-green-400 font-medium text-xs font-mono">{sessionId.slice(-8)}</span>
                </div>
              </div>
            </div>

            {/* Actions */}
            <div className="p-4 border-t border-gray-700 mt-auto">
              <button
                onClick={clearChat}
                className="w-full flex items-center justify-center space-x-2 p-3 bg-red-600/20 hover:bg-red-600/30 text-red-300 rounded-lg transition-colors"
              >
                <Trash2 className="w-4 h-4" />
                <span>Clear Chat</span>
              </button>
            </div>
          </>
        )}
      </div>

      {/* Main Chat Area */}
      <div className="flex-1 flex flex-col">
        
        {/* Chat Header */}
        <div className="bg-gray-800/50 backdrop-blur-sm border-b border-gray-700 p-4">
          <div className="flex items-center justify-between">
            <div className="flex items-center space-x-4">
              <div className="flex items-center space-x-3">
                <div className="w-10 h-10 bg-gradient-to-r from-blue-500 to-purple-500 rounded-xl flex items-center justify-center">
                  <Sparkles className="w-5 h-5 text-white" />
                </div>
                <div>
                  <h2 className="text-xl font-bold">Professional AI Assistant</h2>
                  <div className="flex items-center space-x-2 text-sm text-gray-400">
                    <div className="w-2 h-2 bg-green-400 rounded-full animate-pulse"></div>
                    <span>Online • {models.find(m => m.id === selectedModel)?.name || selectedModel}</span>
                  </div>
                </div>
              </div>
            </div>
            
            <div className="flex items-center space-x-2">
              <div className="text-xs bg-green-500/20 text-green-300 px-3 py-1.5 rounded-full">
                Free Tier
              </div>
            </div>
          </div>
        </div>

        {/* Messages Area */}
        <div className="flex-1 overflow-y-auto p-6 space-y-4">
          {messages.map(message => (
            <ChatMessage
              key={message.id}
              message={message}
              onCopy={handleCopyCode}
              onApplyCode={handleApplyCode}
              onRegenerate={handleRegenerate}
            />
          ))}
          
          {isLoading && (
            <div className="flex justify-start">
              <div className="bg-gray-800/80 border border-gray-600 rounded-xl p-6 backdrop-blur-sm">
                <div className="flex items-center space-x-4">
                  <div className="w-8 h-8 bg-gradient-to-r from-purple-500 to-blue-500 rounded-lg flex items-center justify-center">
                    <Bot className="w-4 h-4 text-white" />
                  </div>
                  <div className="flex items-center space-x-3">
                    <div className="flex space-x-1">
                      <div className="w-2 h-2 bg-blue-500 rounded-full animate-bounce"></div>
                      <div className="w-2 h-2 bg-blue-500 rounded-full animate-bounce" style={{animationDelay: '0.1s'}}></div>
                      <div className="w-2 h-2 bg-blue-500 rounded-full animate-bounce" style={{animationDelay: '0.2s'}}></div>
                    </div>
                    <span className="text-gray-300">AI is analyzing and generating response...</span>
                  </div>
                </div>
              </div>
            </div>
          )}
          
          <div ref={messagesEndRef} />
        </div>

        {/* Input Area */}
        <div className="bg-gray-800/50 backdrop-blur-sm border-t border-gray-700 p-6">
          <div className="max-w-4xl mx-auto">
            <div className="relative">
              <textarea
                ref={textareaRef}
                value={input}
                onChange={(e) => setInput(e.target.value)}
                onKeyDown={handleKeyDown}
                placeholder="Ask me anything about coding, architecture, debugging, or any programming question..."
                className="w-full bg-gray-700/50 border border-gray-600 rounded-xl px-6 py-4 pr-16 text-white placeholder-gray-400 resize-none focus:outline-none focus:ring-2 focus:ring-blue-500/50 focus:border-blue-500/50 transition-all"
                rows="1"
                style={{ minHeight: '60px', maxHeight: '200px' }}
              />
              
              <div className="absolute right-3 bottom-3 flex items-center space-x-2">
                <div className="text-xs text-gray-500">
                  Ctrl+Enter to send
                </div>
                <button
                  onClick={handleSendMessage}
                  disabled={isLoading || !input.trim()}
                  className={`p-3 rounded-lg transition-all ${
                    isLoading || !input.trim()
                      ? 'bg-gray-600 cursor-not-allowed opacity-50'
                      : 'bg-gradient-to-r from-blue-600 to-purple-600 hover:from-blue-700 hover:to-purple-700 shadow-lg hover:shadow-xl transform hover:scale-105'
                  }`}
                >
                  {isLoading ? (
                    <RefreshCw className="w-5 h-5 text-white animate-spin" />
                  ) : (
                    <Send className="w-5 h-5 text-white" />
                  )}
                </button>
              </div>
            </div>
            
            {/* Input Footer */}
            <div className="flex items-center justify-between mt-3 text-xs text-gray-500">
              <div className="flex items-center space-x-4">
                <span>✨ Context-aware responses</span>
                <span>🔒 Secure & private</span>
                <span>⚡ Real-time processing</span>
              </div>
              <div className="flex items-center space-x-2">
                <span>{input.length} characters</span>
                {input.length > 0 && (
                  <>
                    <span>•</span>
                    <span className={input.length > 4000 ? 'text-red-400' : 'text-green-400'}>
                      {input.length > 4000 ? 'Too long' : 'Good length'}
                    </span>
                  </>
                )}
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};

// UUID v4 generator
function generateUUID() {
  return 'xxxxxxxx-xxxx-4xxx-yxxx-xxxxxxxxxxxx'.replace(/[xy]/g, function(c) {
    const r = Math.random() * 16 | 0, v = c === 'x' ? r : (r & 0x3 | 0x8);
    return v.toString(16);
  });
}

export default ProfessionalChatInterface;