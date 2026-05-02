# Human Agent Setup Guide

## Overview
The referee has been modified to support stdin input for human players while maintaining compatibility with AI agents (negamax, minimax, random).

## How It Works

### Human Agent
- When `human_agent` is detected, the subprocess inherits stdin from the parent
- This allows `sys.__stdin__.readline()` in the human agent to read keyboard input
- Method calls between referee and agent are passed via file descriptors 3 and 4
- Player can type moves interactively during their turn

### AI Agents  
- Continue to work as before with pipe-based communication
- No stdin access (as designed)
- No changes to agent code required

## Running the Game

### Human vs Random Agent
```bash
python -m referee human_agent random_agent
```

### Human vs Negamax Agent
```bash
python -m referee human_agent negamax_agent
```

### Human vs Minimax Agent
```bash
python -m referee human_agent minimax_agent
```

## Playing as Human

When it's your turn:
1. The board will be printed to stderr
2. You'll see: `TYPE MOVE (e.g. place 1 1) AND HIT ENTER:`
3. Enter your move in the format specified (e.g., `place 1 1`)
4. Press Enter to confirm
5. If invalid, you'll be prompted to try again

## Technical Implementation

### Modified Files
- `referee/agent/__init__.py` - Detects human_agent and enables stdin
- `referee/agent/client.py` - Sets up FD 3/4 for human_agent communication
- `referee/agent/subprocess.py` - Routes communication via FD 3/4 for human_agent

### Important Notes
- `referee_backup/` remains unchanged (original referee code)
- All AI agents continue to work without modification
- The human_agent uses `sys.__stdin__` to read from keyboard
- All other agent I/O patterns are preserved

## Troubleshooting

If keyboard input doesn't work:
1. Ensure you're running the game in a terminal with TTY support
2. Check that the human_agent package is correctly located at `human_agent/`
3. Verify no other processes are reading from stdin

## Compatibility

- ✅ human_agent - Now works with keyboard input
- ✅ negamax_agent - Unchanged, fully compatible
- ✅ minimax_agent - Unchanged, fully compatible  
- ✅ random_agent - Unchanged, fully compatible
- ✅ agent_hardcoded - Unchanged, fully compatible
