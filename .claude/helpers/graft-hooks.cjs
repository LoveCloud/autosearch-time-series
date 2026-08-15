#!/usr/bin/env node
/**
 * Graft hooks placeholder
 * This script is called by Claude Code hooks for graft-related events
 */

const event = process.argv[2] || 'unknown';

// Silently handle different hook events
switch (event) {
  case 'session-start':
    // Called when a session starts
    break;
  case 'prompt':
    // Called when user submits a prompt
    break;
  case 'post-edit':
    // Called after Write/Edit operations
    break;
  case 'tool-savings':
    // Called after Bash or graft tool usage
    break;
  case 'stop':
    // Called when tool execution is stopped
    break;
  default:
    // Unknown event
    break;
}

// Exit successfully
process.exit(0);
