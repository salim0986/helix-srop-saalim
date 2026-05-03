import httpx
import asyncio
import json

async def run_tests():
    base_url = "http://127.0.0.1:8003"
    
    # 1. Create a session
    print("--- 1. Creating Session ---")
    async with httpx.AsyncClient() as client:
        resp = await client.post(
            f"{base_url}/v1/sessions",
            json={"user_id": "test_user_123", "plan_tier": "enterprise"}
        )
        if resp.status_code != 200:
            print(f"Failed to create session: {resp.text}")
            return
        
        session_id = resp.json()["session_id"]
        print(f"Session created: {session_id}")
        
        # 2. Account Agent Query
        print("\n--- 2. Account Agent Query ---")
        resp = await client.post(
            f"{base_url}/v1/chat/{session_id}",
            json={"content": "What plan am I on?"},
            timeout=30.0
        )
        print(f"Status: {resp.status_code}")
        try:
            body = resp.json()
            print(f"Routed To: {body.get('routed_to')}")
            print(f"Reply: {body.get('reply')}")
        except Exception as e:
            print(f"Error parsing JSON: {resp.text}")
        
        # 3. Smalltalk Query
        print("\n--- 3. Smalltalk Query ---")
        resp = await client.post(
            f"{base_url}/v1/chat/{session_id}",
            json={"content": "Hi there! I just wanted to say hello."},
            timeout=30.0
        )
        print(f"Status: {resp.status_code}")
        try:
            body = resp.json()
            print(f"Routed To: {body.get('routed_to')}")
            print(f"Reply: {body.get('reply')}")
        except Exception as e:
            print(f"Error parsing JSON: {resp.text}")
            
        # 4. Multi-turn Persistence (Context accumulation)
        print("\n--- 4. Multi-turn Persistence Query ---")
        resp = await client.post(
            f"{base_url}/v1/chat/{session_id}",
            json={"content": "Can you remind me what my user ID is?"},
            timeout=30.0
        )
        print(f"Status: {resp.status_code}")
        try:
            body = resp.json()
            print(f"Routed To: {body.get('routed_to')}")
            print(f"Reply: {body.get('reply')}")
        except Exception as e:
            print(f"Error parsing JSON: {resp.text}")

        # 4.5 Knowledge Agent Query
        print("\n--- 4.5 Knowledge Agent Query ---")
        resp = await client.post(
            f"{base_url}/v1/chat/{session_id}",
            json={"content": "How do I rotate a deploy key on Helix?"},
            timeout=30.0
        )
        print(f"Status: {resp.status_code}")
        try:
            body = resp.json()
            print(f"Routed To: {body.get('routed_to')}")
            print(f"Reply: {body.get('reply')}")
        except Exception as e:
            print(f"Error parsing JSON: {resp.text}")

        # 5. Streaming Endpoint
        print("\n--- 5. Streaming Endpoint ---")
        print("Sending: 'What are my recent builds?'")
        async with client.stream(
            "POST",
            f"{base_url}/v1/chat/{session_id}/stream",
            json={"content": "What are my recent builds?"},
            timeout=30.0
        ) as response:
            print(f"Status: {response.status_code}")
            async for line in response.aiter_lines():
                if line:
                    print(line)

if __name__ == "__main__":
    asyncio.run(run_tests())
