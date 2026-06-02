# Critical Design Choices

## 1. Detection Model Selection
**Options Considered**: 
1) YOLOv8 + ByteTrack 
2) RT-DETR 
3) MediaPipe

**AI Suggestion**: When evaluating the optimal Computer Vision stack, the AI strongly recommended adopting the YOLOv8 architecture paired with the ByteTrack multi-object tracking algorithm. The LLM highlighted that this combination offers an unparalleled optimal balance of high-throughput inference speed and precision on consumer hardware. Furthermore, it cited ByteTrack's exceptional ability to maintain tracking IDs across frames even during brief occlusions, which is notoriously common in crowded retail environments.

**My Choice & Rationale**: I chose to proceed with **YOLOv8 + ByteTrack**. While an architecture like RT-DETR (Real-Time DEtection TRansformer) provides slightly higher accuracy on benchmark datasets, it is fundamentally heavier computationally. Scaling RT-DETR to process 40 stores streaming 3 separate camera angles each would drastically inflate GPU infrastructure costs. Conversely, MediaPipe is highly efficient and excellent for edge devices, but it severely lacks the robust, community-supported multi-object tracking capabilities necessary to accurately manage dense retail scenarios, such as tracking individuals within a tightly packed billing queue or handling group entries.

## 2. Event Schema Design Rationale
**Options Considered**: 
1) Frame-level streaming (Emitting bounding boxes coordinates for every single frame). 
2) Event-driven streaming (Emitting only logical state-change events).

**AI Suggestion**: The AI suggested adopting a state-change event model to save bandwidth, but its initial schema proposal was extremely rigid. It failed to include any structural affordances (like a `metadata` dictionary block) for passing context-specific variables such as `queue_depth`.

**My Choice & Rationale**: I opted for **State-Change Events (Entry, Zone Dwell, Exit)** augmented with a highly flexible JSON `metadata` block. Streaming bounding boxes at 15 frames per second to a FastAPI layer would generate a catastrophic volume of network traffic and instantly overwhelm any relational database backend. Instead, I architected the detection layer to act as a sophisticated state machine. It buffers positions and only emits a finalized JSON event when a highly meaningful, actionable business behavior occurs (for instance, a customer dwelling in a zone for 30+ seconds continuously). The inclusion of the `metadata` block handles critical edge cases (like dynamic billing queue depth or SKU correlations) without bloating or mutating the base schema requirements.

## 3. API Architecture Choice
**Options Considered**: 
1) In-memory Data Structures (Lists/Dictionaries).
2) Embedded Relational Database (SQLite).

**AI Suggestion**: To optimize for development speed, the AI initially generated boilerplate API code utilizing an in-memory `List[StoreEvent]`. It argued that an in-memory python list was the fastest way to prototype the system and achieve the minimum viable product for the challenge.

**My Choice & Rationale**: I completely overrode the AI's naive approach and chose to implement an **Embedded SQLite database**. The fundamental business requirements for this challenge dictate the execution of highly complex time-window operations—specifically, correlating raw POS transactions to store visitor events within strict 5-minute rolling windows. Attempting to execute this logic by manually looping over an in-memory Python list is severely error-prone, completely lacks thread safety, and scales exceptionally poorly as the payload volume increases. SQLite natively handles advanced time-window mathematical joins, robust indexing, and completely resolves idempotency via constraints on the `event_id` primary key, all while remaining totally embedded and requiring zero external container configuration.
