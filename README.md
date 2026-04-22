# Personalized Learning with Spaced Repetition - Frontend

A modern, interactive frontend for personalized learning powered by spaced repetition algorithms. Built with [Next.js](https://nextjs.org) and TypeScript.

## Features

- **Dashboard**: Overview of learning progress and statistics
- **Concepts Management**: Organize and manage learning concepts
- **Spaced Repetition Memory System**: Adaptive learning based on forgetting curve
- **Knowledge Graph Visualization**: Visual representation of concept relationships
- **Q&A Practice**: Practice questions organized by concepts
- **AI Agent Interface**: AI-powered learning assistance
- **File Upload**: Import learning materials and concepts
- **Responsive Design**: Works seamlessly on desktop and mobile

## Project Structure

```
src/
├── app/                      # Next.js app routes
│   ├── app/                 # Authenticated app routes
│   │   ├── (shell)/         # Grouped routes with shared layout
│   │   │   ├── dash/        # Dashboard
│   │   │   ├── concepts/    # Concepts management
│   │   │   ├── memory/      # Memory system
│   │   │   ├── graph/       # Knowledge graph
│   │   │   ├── agent/       # AI agent
│   │   │   └── upload/      # File upload
│   │   └── qna/             # Q&A by concept
│   ├── layout.tsx           # Root layout
│   ├── page.tsx             # Landing page
│   └── globals.css          # Global styles
├── components/              # Reusable React components
│   └── Sidebar.tsx          # Navigation sidebar
├── data/                    # Data models and constants
│   ├── concepts.ts          # Learning concepts
│   ├── sources.ts           # Content sources
│   ├── edges.ts             # Concept relationships
│   └── extracted.ts         # Extracted learning materials
└── lib/                     # Utility functions
    ├── graph.ts             # Graph operations
    └── memory.ts            # Spaced repetition logic
```

## Getting Started

### Prerequisites
- Node.js 18+ 
- npm or yarn

### Installation

```bash
npm install
# or
yarn install
```

### Development

Run the development server:

```bash
npm run dev
# or
yarn dev
```

Open [http://localhost:3000](http://localhost:3000) in your browser.

### Build

```bash
npm run build
npm start
```

## Technology Stack

- **Framework**: Next.js 15+
- **Language**: TypeScript
- **Styling**: CSS Modules
- **State Management**: React hooks

## Contributing

1. Create a feature branch from `main`
2. Make your changes with clear, atomic commits
3. Submit a pull request with a detailed description

## License

See LICENSE file for details.
