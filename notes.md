# Refactoring Design Notes

## Design Decisions

### 1. Separation of Concerns
The refactored codebase is organized into distinct modules following the separation of concerns principle:

- **API Layer** (`api/`): Handles HTTP request/response logic, input validation, and routing. This layer is decoupled from business logic and can be easily replaced or extended.

- **Service Layer** (`services/`): Contains all business logic components:
  - `EmbeddingService`: Encapsulates embedding generation logic, making it easy to swap implementations (e.g., replace fake embeddings with a real model).
  - `DocumentStore`: Abstract interface with concrete implementations (`QdrantStore`, `InMemoryStore`) following the Strategy pattern. This allows seamless switching between storage backends.
  - `RagWorkflow`: Manages the LangGraph workflow orchestration, keeping the graph construction and execution logic isolated.

- **Application Layer** (`main.py`): Acts as the composition root, wiring all dependencies together using explicit dependency injection rather than global variables.

### 2. Explicit Dependencies
All dependencies are passed explicitly through constructors, eliminating global state. This approach:
- Makes dependencies visible and traceable
- Enables easy unit testing through mocking
- Allows for flexible configuration and testing scenarios
- Follows the Dependency Inversion Principle by depending on abstractions (e.g., `DocumentStore` interface)

### 3. Controller Pattern
The `RagController` class encapsulates HTTP request handling logic and coordinates between services. This keeps route handlers thin and delegates business operations to appropriate services, improving testability and maintainability.

### 4. Factory Function for Document Store
The `create_document_store()` factory function handles the Qdrant initialization and fallback logic in one place, making it easy to modify storage initialization without affecting the rest of the codebase.

## Trade-off Considered

**In-Memory Store Search Implementation**: The original code uses simple text matching for in-memory search (checking if query text exists in document text), which doesn't leverage embeddings. I considered two approaches:

1. **Store embeddings in memory and implement vector similarity search**: This would be more consistent with the Qdrant implementation but adds complexity and requires implementing a similarity search algorithm (e.g., cosine similarity with linear search).

2. **Keep simple text matching** (chosen): This matches the original behavior exactly and is simpler to maintain. The trade-off is that in-memory search behaves differently than Qdrant search, but this is acceptable as a fallback mechanism.

I chose option 2 to maintain behavioral compatibility with the original code and keep the implementation straightforward. In a production system, option 1 would be preferable for consistency, but it would require additional dependencies or custom implementation.

## Maintainability Improvements

1. **Testability**: Each component can be tested in isolation. For example, `EmbeddingService` can be tested without FastAPI, `RagWorkflow` can be tested with mock stores, and API endpoints can be tested with mock services.

2. **Modularity**: Changes to one component (e.g., switching embedding models) don't require modifying unrelated code. The interface-based design allows swapping implementations without breaking dependencies.

3. **Readability**: Code is organized logically with clear responsibilities. New developers can quickly understand the structure and locate relevant code.

4. **Extensibility**: Adding new features (e.g., document deletion, different embedding models, additional workflow nodes) is straightforward without disrupting existing functionality.

5. **Configuration Management**: Service initialization is centralized in `main.py`, making it easy to modify configuration (e.g., vector size, Qdrant URL) or add environment-based configuration in the future.

6. **Error Handling**: Error handling is localized to appropriate layers (e.g., HTTP exceptions in routes, service-level exceptions in services), making debugging easier.

