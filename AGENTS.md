# Using dev-agent with AI Agents

This document provides a guide for AI agents to effectively use the `dev-agent` tool to automate and enhance software development workflows.

## Overview

The `dev-agent` is a powerful command-line tool that leverages AI to assist in the software development process. It follows a four-phase workflow:

1.  **Indexing**: Analyzes the codebase to understand its structure, dependencies, and patterns.
2.  **Specification**: Generates a project specification based on the initial analysis or user input.
3.  **Design**: Creates a technical design document based on the specification.
4.  **Implementation**: Generates code and tests based on the design.

## Installation and Configuration

As an AI agent, you can install and configure the `dev-agent` using the following commands:

### Installation

```bash
# Install dependencies
uv sync --dev
```

### Configuration

The `dev-agent` requires access to an AI provider (either Azure OpenAI or Google Gemini) to function. You can configure this using environment variables.

**For Azure OpenAI:**

```bash
export AZURE_OPENAI_ENDPOINT="<your-endpoint>"
export AZURE_OPENAI_API_KEY="<your-api-key>"
export AZURE_OPENAI_API_VERSION="2024-02-15-preview"
export AZURE_OPENAI_DEPLOYMENT_NAME="gpt-4"
export AZURE_OPENAI_EMBEDDING_DEPLOYMENT="text-embedding-ada-002"
```

**For Google Gemini:**

```bash
export GEMINI_API_KEY="<your-gemini-api-key>"
export GEMINI_MODEL_NAME=gemini-2.5-flash-lite
export GEMINI_EMBEDDING_MODEL=gemini-embedding-001
export PREFERRED_LLM_PROVIDER=gemini
export GEMINI_EMBEDDING_DIMENSION=3072
```

## Non-Interactive Usage

While `dev-agent` is primarily an interactive tool, it can be used in a non-interactive way for automation by providing the necessary configuration through environment variables and command-line options.

### Initialize a Project

To initialize a project in a non-interactive way, make sure you have set the environment variables for your chosen AI provider. Then, run the `init` command with the `--provider` option:

```bash
# For Azure OpenAI
uv run dev-agent init /path/to/project --provider azure_openai

# For Google Gemini
uv run dev-agent init /path/to/project --provider gemini
```

This will create a `.dev_agent` directory in your project and perform the initial indexing of your codebase without any interactive prompts.

### Running Workflow Phases

Currently, the workflow phases (`specification`, `design`, `implementation`) are designed to be interactive and require user approval. Non-interactive execution of these phases is not yet supported.

## Example: Documenting an Existing Codebase

Here is an example of how an AI agent can use `dev-agent` to document an existing codebase in a non-interactive way:

1.  **Set up the environment:** Make sure `dev-agent` is installed and the AI provider is configured with environment variables.

2.  **Navigate to the project directory:**
    ```bash
    cd /path/to/existing/project
    ```

3.  **Initialize the project and run indexing:**
    ```bash
    # For Azure OpenAI
    uv run dev-agent init . --provider azure_openai

    # For Google Gemini
    uv run dev-agent init . --provider gemini
    ```

This will index the entire codebase and create the initial project structure. The generated documents and index can be found in the `.dev_agent` directory.