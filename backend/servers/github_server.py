# servers/github_server.py

import asyncio
import logging
import os
from fastmcp import FastMCP
from contextlib import asynccontextmanager
from github import Github, Auth, PaginatedList
from typing import Union, Dict, List, Any
# FIXED: Add dotenv import
from dotenv import load_dotenv

# FIXED: Load environment variables from the .env file
load_dotenv()
# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# --- Lifespan Management ---
@asynccontextmanager
async def lifespan(app: FastMCP):
    """
    Lifespan management for the FastMCP server.
    Initializes the Github client on startup.
    """
    github_token = os.getenv("GITHUB_TOKEN")
    if not github_token:
        raise ValueError("GITHUB_TOKEN environment variable is not set")
    
    # Use asyncio.to_thread for the synchronous Github client initialization
    # to avoid blocking startup, although it's usually fast.
    auth = await asyncio.to_thread(Auth.Token, github_token)
    app.github_client = await asyncio.to_thread(Github, auth=auth)
    
    logger.info("Github client initiated")
    yield
    # FIXED: The PyGithub client does not have a .close() method.
    # It doesn't hold persistent connections, so no explicit close is needed.
    logger.info("Github server shutting down.")

# --- MCP Server ---
mcp = FastMCP(name="github_mcp_server", lifespan=lifespan)

# --- Helper for blocking calls ---
def _blocking_call(func, *args, **kwargs):
    """Helper function to run synchronous PyGithub calls."""
    return func(*args, **kwargs)

# --- MCP Tools ---
@mcp.tool()
async def search_repositories_by_keyword(keyword: str, limit: int = 5) -> List[Dict[str, str]]:
    """
    Searches for GitHub repositories that match a given keyword.
    This tool is useful when the full repository name (owner/repo_name) is unknown.

    Args:
        keyword (str): A keyword to search for in repository names and descriptions.
        limit (int): The maximum number of results to return. Defaults to 5.

    Returns:
        A list of dictionaries, each representing a repository with its 'full_name' and 'description'.
        Returns an empty list if no repositories are found or an error occurs.
    """
    try:
        # CRITICAL FIX: Run the blocking API call in a separate thread.
        results: PaginatedList = await asyncio.to_thread(
            _blocking_call, mcp.github_client.search_repositories, query=keyword
        )
        
        found_repos = []
        # IMPROVED: Iterate safely and respect the limit.
        for repo in results[:limit]:
            found_repos.append({"full_name": repo.full_name, "description": repo.description or "No description provided."})
        
        if not found_repos:
            logger.info(f"No repositories found matching '{keyword}'.")
        return found_repos

    except Exception as e:
        logger.error(f"Error searching repositories for keyword '{keyword}': {e}", exc_info=True)
        # IMPROVED: Return a consistent type (empty list) on error.
        return []

@mcp.tool()
async def get_all_user_repo() -> List[str]:
    """
    Get all repository names for the authenticated GitHub user.

    Returns:
        A list of repository full names (e.g., "owner/repo_name").
        Returns an empty list if an error occurs.
    """
    try:
        # CRITICAL FIX: Run the blocking API call in a separate thread.
        user_repos = await asyncio.to_thread(mcp.github_client.get_user().get_repos)
        repo_list = [repo.full_name for repo in user_repos]
        return repo_list
    except Exception as e:
        logger.error(f"Error getting user repositories: {e}", exc_info=True)
        return []

@mcp.tool()
async def get_all_branches(repo_name: str) -> List[str]:
    """
    Get all branch names for a specified GitHub repository.

    Args:
        repo_name (str): The full name of the repository (e.g., "octocat/Spoon-Knife").

    Returns:
        A list of branch names. Returns an empty list on error (e.g., repo not found).
    """
    try:
        # CRITICAL FIX: Run the blocking API calls in a separate thread.
        repo = await asyncio.to_thread(mcp.github_client.get_repo, repo_name)
        branches = await asyncio.to_thread(repo.get_branches)
        return [branch.name for branch in branches]
    except Exception as e:
        # FIXED: Corrected log message.
        logger.error(f"Error getting branches for repo '{repo_name}': {e}", exc_info=True)
        return []

@mcp.tool()
async def get_all_commits(repo_name: str, limit: int = 10) -> List[Dict[str, Any]]:
    """
    Get recent commits for a specified GitHub repository.

    Args:
        repo_name (str): The full name of the repository (e.g., "octocat/Spoon-Knife").
        limit (int): The maximum number of commits to return. Defaults to 10.

    Returns:
        A list of dictionaries, each with commit 'sha', 'author', 'date', and 'message'.
        Returns an empty list on error.
    """
    try:
        # CRITICAL FIX: Run the blocking API call in a separate thread.
        repo = await asyncio.to_thread(mcp.github_client.get_repo, repo_name)
        commits = await asyncio.to_thread(repo.get_commits)
        
        # IMPROVED: Use a list of dicts to avoid data loss and provide more info.
        commit_details = []
        for commit in commits[:limit]:
            commit_details.append({
                "sha": commit.sha,
                "author": commit.commit.author.name,
                "date": commit.commit.author.date.isoformat(),
                "message": commit.commit.message.split('\n')[0] # First line of message
            })
        return commit_details
    except Exception as e:
        logger.error(f"Error getting commits for repo '{repo_name}': {e}", exc_info=True)
        return []

@mcp.tool()
async def get_all_issues(repo_name: str, state: str = "open") -> List[Dict[str, Any]]:
    """
    Get issues for a specified GitHub repository.

    Args:
        repo_name (str): The full name of the repository (e.g., "octocat/Spoon-Knife").
        state (str): The state of the issues to return ('open', 'closed', 'all'). Defaults to 'open'.

    Returns:
        A list of dictionaries, each representing an issue with its title, number, and body.
        Returns an empty list on error.
    """
    # FIXED: The type hint was -> str, now it's -> List[Dict[str, Any]]
    try:
        # CRITICAL FIX: Run the blocking API call in a separate thread.
        repo = await asyncio.to_thread(mcp.github_client.get_repo, repo_name)
        issues = await asyncio.to_thread(repo.get_issues, state=state)
        
        # IMPROVED: Return structured data (list of dicts) instead of formatted strings.
        # This is much easier for an LLM to parse and use.
        issue_list = [
            {"title": issue.title, "number": issue.number, "body": issue.body or ""}
            for issue in issues
        ]
        return issue_list
    except Exception as e:
        # FIXED: Corrected log message.
        logger.error(f"Error getting issues for repo '{repo_name}': {e}", exc_info=True)
        return []

async def main():
    await mcp.run_async(transport="streamable-http", host="127.0.0.1", port=9002)

if __name__ == "__main__":
    asyncio.run(main())