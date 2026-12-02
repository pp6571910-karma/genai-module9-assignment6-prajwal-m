# Task 2 Write-up: Temperature Impact on Creative Writer vs. Python Expert

Adjusting the Temperature slider from 0.0 to 0.9 changes how deterministic or exploratory the local Ollama model (llama3 or mistral) is when generating tokens, and its impact looks very different across personas.

At temperature 0.0, the model favors the highest-probability tokens consistently. For the Python Expert persona, 0.0 is generally ideal because syntax, function names, and step-by-step code explanations stay predictable, concise, and repeatable across runs. For example, asking for a function to filter active users at 0.0 produces clean, standard Python with minimal stylistic variation. Raising temperature to 0.9 for Python Expert can introduce more varied variable names or alternative idioms, which can be helpful when brainstorming approaches, though too much randomness can occasionally make edge cases or explanations slightly less uniform.

For the Creative Writer persona, temperature 0.0 can feel overly safe, repetitive, or formulaic—even when prompted for vivid storytelling without bullet points. Moving toward temperature 0.7 to 0.9 opens up richer metaphors, fresher imagery, and more varied narrative phrasing, making creative responses feel much more engaging while still obeying system prompt constraints.
