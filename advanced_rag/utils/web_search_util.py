from duckduckgo_search import DDGS
from typing import List, Dict

class ServamSearch:
    """
    Search tool specifically restricted to Servam AI content.
    """
    def __init__(self):
        self.ddgs = DDGS()

    def search(self, query: str, max_results: int = 5) -> List[Dict[str, str]]:
        # Enforce Servam AI context
        search_query = f'"Servam AI" {query}'
        
        results = []
        try:
            # Using the text method for standard search
            for r in self.ddgs.text(search_query, max_results=max_results):
                results.append({
                    "title": r.get("title", "No Title"),
                    "snippet": r.get("body", r.get("snippet", "")),
                    "link": r.get("href", r.get("link", ""))
                })
        except Exception as e:
            print(f"Web search error: {e}")
            
        return results

    def format_results_for_prompt(self, results: List[Dict[str, str]]) -> str:
        if not results:
            return "No relevant web information found for Servam AI."
        
        formatted = "ADDITIONAL WEB CONTEXT (Servam AI verified):\n"
        for i, res in enumerate(results, 1):
            formatted += f"\n[{i}] {res['title']}\nSnippet: {res['snippet']}\nURl: {res['link']}\n"
        return formatted
