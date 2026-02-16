import asyncio
from backend import GraphFoundationModel
from orchestrator import decide_action

async def main():
    # 1. Initialize the Backend (The Body)
    print("Initializing Graph Foundation Model... (This might take a moment)")
    rag_model = GraphFoundationModel()
    
    # CRITICAL FIX: Explicitly await the initialization logic
    await rag_model.initialize()
    print("SUCCESS: Model and Pipeline Status Initialized.\n")
    
    # Define test cases
    test_inputs = [
        "What is the main topic of this system?",            # Should be SEARCH
        "Apples are red and grow on trees.",                 # Should be UPDATE
        "Who is the author of the LightRAG paper?",          # Should be SEARCH
        "The project deadline is moved to March 15th.",      # Should be UPDATE
        "What color are Apples?",                            # Should be SEARCH
        "Remind me, when was the project deadline?"          # Should be SEARCH
    ]

    print("\n--- STARTING ASYNC TEST LOOP ---\n")

    for user_input in test_inputs:
        print(f"User Input: '{user_input}'")
        
        # 2. Test the Orchestrator (The Brain) - this remains synchronous
        try:
            decision = decide_action(user_input)
            print(f"  -> Orchestrator Decision: {decision}")
        except Exception as e:
            print(f"  -> ORCHESTRATOR ERROR: {e}")
            continue
        
        # 3. Test the Execution (Connecting Brain to Body)
        if decision['action'] == 'SEARCH':
            print("  -> ACTION: Querying Graph...")
            try:
                # FIX: Added 'await'
                result = await rag_model.query(decision['query'])
                print(f"  -> RESULT: {str(result)[:100]}...") 
            except Exception as e:
                print(f"  -> ERROR: {e}")
                
        elif decision['action'] == 'UPDATE':
            print("  -> ACTION: Updating Graph...")
            try:
                # FIX: Added 'await'
                await rag_model.insert(decision['content'])
                print("  -> SUCCESS: Knowledge added.")
            except Exception as e:
                print(f"  -> ERROR: {e}")
        
        print("-" * 40)

if __name__ == "__main__":
    asyncio.run(main())