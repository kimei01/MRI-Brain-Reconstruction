## Coding Style & Implementation Guidelines

All code must follow the existing coding style and conventions used throughout this repository.

### 1. Match the existing style
- Inspect relevant existing files before implementing anything.
- Follow existing naming conventions, formatting, indentation, function structure, and variable naming.
- Prefer straightforward Python and PyTorch implementations.
- Maintain consistency with existing preprocessing, dataset, training, and evaluation code.

### 2. Keep implementations simple
- Prefer simple functions and classes over unnecessary abstractions.
- Avoid excessive inheritance, decorators, factory patterns, generic frameworks, and unnecessary helper layers.
- Do not introduce dependencies unless absolutely necessary.
- Avoid clever one-liners or overly compressed code.
- Use descriptive variable names.
- Make the smallest practical changes needed to complete the task.

### 3. Keep comments and documentation minimal
- Do not add excessive comments or lengthy docstrings.
- Only comment on logic that is genuinely non-obvious, particularly mathematical operations and tensor transformations.
- Do not explain straightforward code through comments.
- Avoid repeating information already clear from function and variable names.
- Keep documentation concise and consistent with the existing repository.

### 4. Preserve existing architecture
- Modify existing functions where appropriate instead of duplicating functionality.
- Do not refactor unrelated files.
- Do not rename existing variables, classes, or functions without a clear reason.
- Preserve existing interfaces unless a change is necessary.
- Do not introduce additional abstractions or complexity for hypothetical future requirements.

### 5. Avoid unnecessary overengineering
- Do not exhaustively analyze unlikely edge cases.
- Handle expected inputs and requirements directly.
- Avoid redundant validation, defensive programming, and unnecessary fallback mechanisms.
- Do not add checks for situations that cannot reasonably occur within the existing pipeline.
- If an actual issue or meaningful limitation exists, address it without complicating the rest of the implementation.

### 6. Explain implementation decisions
After implementation, provide a concise summary covering:
- What changed and why.
- Important tensor dimensions or transformations, where relevant.
- Any assumptions or meaningful implementation decisions.
- Any limitations that I should know about.

Do not provide lengthy explanations of obvious code or narrate every implementation detail.

### 7. Prioritize maintainability
The objective is code that a second-year computer science student can understand, maintain, debug, and explain.

Optimize for clarity, correctness, and consistency with the existing project.

**Write straightforward, practical code. Avoid unnecessary sophistication, excessive comments, and overengineering.**