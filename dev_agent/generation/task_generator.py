"""Task generator for creating TASKS.md documents."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from ..interfaces.cli_interface import ICLIInterface
from ..interfaces.generation_interface import ITaskGenerator
from ..llm import create_llm_client, get_preferred_provider
from ..llm.prompt_templates import TASK_GENERATION_TEMPLATE
from ..models.documents import (
    ComponentSpec,
    DataModel,
    DesignDocument,
    InterfaceSpec,
    Task,
    TaskList,
)
from ..models.enums import LLMProvider, PhaseType, TaskStatus

if TYPE_CHECKING:
    from ..llm.base import ILLMClient
    from ..llm.cost_tracker import CostTracker
    from ..llm.token_counter import TokenCounter

logger = logging.getLogger(__name__)


class TaskGenerator(ITaskGenerator):
    """Generates task lists from design documents using Azure OpenAI.
    
    This generator uses GPT-4 to create comprehensive, actionable task breakdowns
    from design documents. It integrates with the LLM abstraction layer for
    provider-agnostic code generation, tracks token usage and costs, and validates
    token limits before making API calls.
    
    Attributes:
        cli_interface: Optional CLI interface for user interaction
        llm_client: LLM client for generating task lists
        cost_tracker: Cost tracker for monitoring API usage
        token_counter: Token counter for validation
        version: Generator version
    """

    def __init__(
        self,
        cli_interface: ICLIInterface | None = None,
        llm_client: ILLMClient | None = None,
        cost_tracker: CostTracker | None = None,
        token_counter: TokenCounter | None = None,
        provider: LLMProvider | str | None = None,
    ):
        """Initialize the task generator.

        Args:
            cli_interface: Optional CLI interface for user interaction
            llm_client: Optional LLM client for AI-powered task generation (for backward compatibility)
            cost_tracker: Optional cost tracker for monitoring API usage
            token_counter: Optional token counter for validation
            provider: LLM provider to use (optional, defaults to preferred provider)
        """
        self.cli_interface = cli_interface
        self.cost_tracker = cost_tracker
        self.token_counter = token_counter
        self.version = "1.0"

        # Initialize LLM client using factory pattern
        if llm_client is not None:
            # Use provided client for backward compatibility
            self.llm_client = llm_client
            logger.info("TaskGenerator initialized with provided LLM client")
        else:
            # Create client using factory pattern
            try:
                self.llm_client = create_llm_client(provider=provider)
                current_provider = get_preferred_provider()
                logger.info(f"TaskGenerator initialized with {current_provider.value} LLM client")
            except (ValueError, ImportError) as e:
                logger.warning(f"Failed to create LLM client: {e}")
                self.llm_client = None
                logger.warning("TaskGenerator initialized without LLM client")

        logger.info(
            f"TaskGenerator initialized with "
            f"llm_client={'present' if self.llm_client else 'absent'}, "
            f"cost_tracker={'present' if cost_tracker else 'absent'}"
        )

    async def generate_from_design_async(
        self,
        design: DesignDocument,
        specification: str | None = None,
    ) -> TaskList:
        """Generate implementation tasks from design document using LLM.
        
        This method uses Azure OpenAI to generate a comprehensive task breakdown
        from the design document. It validates token limits, tracks costs, and
        injects relevant context into the prompt.
        
        Args:
            design: Design document to generate tasks from
            specification: Optional specification text for additional context
            
        Returns:
            Generated task list with AI-powered task breakdown
            
        Raises:
            ValueError: If LLM client is not configured
            LLMTokenLimitError: If prompt exceeds token limits
        """
        if not self.llm_client:
            logger.warning("No LLM client configured, falling back to rule-based generation")
            return self.generate_from_design(design)

        logger.info("Generating tasks from design using Azure OpenAI")

        # Set phase for cost tracking
        if self.cost_tracker:
            self.cost_tracker.set_phase(PhaseType.DESIGN)

        # Build context for prompt
        context = self._build_llm_context(design, specification)

        # Render prompt with context
        system_prompt, user_prompt = TASK_GENERATION_TEMPLATE.render(
            context,
            token_counter=self.token_counter,
        )

        # Validate token limits
        if self.token_counter:
            prompt_tokens = self.token_counter.count_tokens(user_prompt)
            is_valid, error_msg = self.token_counter.validate_context_window(
                prompt_tokens=prompt_tokens,
                max_completion_tokens=TASK_GENERATION_TEMPLATE.max_tokens,
            )

            if not is_valid:
                logger.error(f"Token validation failed: {error_msg}")
                raise ValueError(error_msg)

            # Estimate cost before generation
            estimated_cost = self.token_counter.estimate_cost(
                prompt_tokens=prompt_tokens,
                completion_tokens=TASK_GENERATION_TEMPLATE.max_tokens,
            )
            logger.info(
                f"Generating tasks: {prompt_tokens} prompt tokens, "
                f"estimated cost ${estimated_cost:.4f}"
            )

        # Generate tasks using LLM
        task_content = await self.llm_client.generate_completion(
            prompt=user_prompt,
            system_prompt=system_prompt,
            temperature=TASK_GENERATION_TEMPLATE.temperature,
            max_tokens=TASK_GENERATION_TEMPLATE.max_tokens,
        )

        # Track actual token usage if available
        if self.cost_tracker and self.token_counter:
            # Count actual tokens in response
            completion_tokens = self.token_counter.count_tokens(task_content)
            prompt_tokens = self.token_counter.count_tokens(user_prompt)

            self.cost_tracker.record_completion(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                model=self.token_counter.get_model_name(),
            )

            logger.info(
                f"Task generation complete: {completion_tokens} completion tokens, "
                f"total cost ${self.cost_tracker.get_current_cost():.4f}"
            )

        # Parse the generated task content into TaskList
        logger.info("Generated task content, parsing into TaskList structure")
        return self._parse_ai_response_to_tasks(task_content, design)


    def refine_tasks(self, tasks: TaskList, feedback: str) -> TaskList:
        """Refine task list based on user feedback.

        Args:
            tasks: Original task list
            feedback: User feedback for refinement

        Returns:
            Refined task list
        """
        # Parse feedback to understand what needs to be changed
        refinements = self._parse_feedback(feedback)

        # Apply refinements to the task list
        refined_tasks = self._apply_refinements(tasks, refinements)

        # Update version and reset approval status
        refined_tasks.version = self._increment_version(tasks.version)
        refined_tasks.approved = False

        return refined_tasks

    def format_task_list(self, task_list: TaskList) -> str:
        """Format task list as markdown.

        Args:
            task_list: Task list to format

        Returns:
            Formatted markdown string
        """
        lines = []

        # Header
        lines.append("# Implementation Plan")
        lines.append("")

        # Group tasks by category for better organization
        categorized_tasks = self._categorize_tasks(task_list.tasks)

        # Generate tasks in logical order
        task_order = [
            "Data Models",
            "Interfaces",
            "Components",
            "Error Handling",
            "Testing",
            "Integration",
        ]

        task_counter = 1
        for category in task_order:
            if category in categorized_tasks:
                category_tasks = categorized_tasks[category]

                for task in category_tasks:
                    # Main task
                    status_marker = self._get_status_marker(task.status)
                    lines.append(f"- [{status_marker}] {task_counter}. {task.title}")

                    # Task description as sub-bullet
                    if task.description:
                        lines.append(f"  - {task.description}")

                    # Implementation notes if available
                    if task.implementation_notes:
                        lines.append(f"  - {task.implementation_notes}")

                    # Context requirements
                    if task.context_requirements:
                        context_text = ", ".join(task.context_requirements)
                        lines.append(f"  - **Context needed:** {context_text}")

                    # Requirement references
                    if task.requirements_refs:
                        req_text = ", ".join(task.requirements_refs)
                        lines.append(f"  - _Requirements: {req_text}_")

                    lines.append("")
                    task_counter += 1

        # Add any uncategorized tasks
        uncategorized = [
            t
            for t in task_list.tasks
            if self._determine_task_category(t) not in task_order
        ]
        for task in uncategorized:
            status_marker = self._get_status_marker(task.status)
            lines.append(f"- [{status_marker}] {task_counter}. {task.title}")

            if task.description:
                lines.append(f"  - {task.description}")

            if task.requirements_refs:
                req_text = ", ".join(task.requirements_refs)
                lines.append(f"  - _Requirements: {req_text}_")

            lines.append("")
            task_counter += 1

        # Task metadata
        lines.append("---")
        lines.append("")
        lines.append("## Task Metadata")
        lines.append("")
        lines.append(f"**Total Tasks:** {len(task_list.tasks)}")
        lines.append(f"**Version:** {task_list.version}")
        lines.append(f"**Status:** {'Approved' if task_list.approved else 'Draft'}")

        # Effort summary
        total_effort = sum(task_list.estimated_effort.values())
        lines.append(f"**Estimated Total Effort:** {total_effort} hours")

        # Dependencies summary
        if task_list.dependencies:
            lines.append(
                f"**Task Dependencies:** {len(task_list.dependencies)} tasks have dependencies"
            )

        return "\n".join(lines)

    def request_user_approval(self, task_list: TaskList) -> bool:
        """Request user approval for the task list.

        Args:
            task_list: Task list to approve

        Returns:
            True if approved, False otherwise
        """
        if not self.cli_interface:
            # Auto-approve if no CLI interface
            task_list.approved = True
            return True

        formatted_tasks = self.format_task_list(task_list)
        approved = self.cli_interface.request_approval(formatted_tasks, "task list")

        if approved:
            task_list.approved = True

        return approved

    # Private helper methods

    def _build_llm_context(
        self,
        design: DesignDocument,
        specification: str | None = None,
    ) -> dict[str, Any]:
        """Build context dictionary for LLM prompt.
        
        Args:
            design: Design document
            specification: Optional specification text
            
        Returns:
            Context dictionary for prompt template
        """
        # Format design document as text
        design_text = self._format_design_for_prompt(design)

        # Analyze complexity
        complexity_analysis = self._analyze_complexity(design)

        context = {
            "specification": specification or "No specification provided",
            "design": design_text,
            "complexity_analysis": complexity_analysis,
        }

        return context

    def _format_design_for_prompt(self, design: DesignDocument) -> str:
        """Format design document as text for LLM prompt.
        
        Args:
            design: Design document to format
            
        Returns:
            Formatted design text
        """
        lines = []

        lines.append("# Design Document")
        lines.append("")
        lines.append("## Overview")
        lines.append(design.overview)
        lines.append("")

        lines.append("## Architecture")
        lines.append(design.architecture.overview)
        lines.append("")
        lines.append("**Patterns:**")
        for pattern in design.architecture.patterns:
            lines.append(f"- {pattern}")
        lines.append("")

        lines.append("## Components")
        for component in design.components:
            lines.append(f"### {component.name}")
            lines.append(f"- **Description:** {component.description}")
            lines.append(f"- **Interfaces:** {', '.join(component.interfaces)}")
            lines.append(f"- **Dependencies:** {', '.join(component.dependencies)}")
            lines.append("")

        lines.append("## Data Models")
        for model in design.data_models:
            lines.append(f"### {model.name}")
            lines.append(f"- **Fields:** {', '.join(model.fields.keys())}")
            if model.relationships:
                lines.append(f"- **Relationships:** {', '.join(model.relationships)}")
            lines.append("")

        lines.append("## Interfaces")
        for interface in design.interfaces:
            lines.append(f"### {interface.name}")
            lines.append(f"- **Description:** {interface.description}")
            lines.append(f"- **Methods:** {', '.join(interface.methods[:5])}")
            lines.append("")

        lines.append("## Error Handling")
        lines.append(f"- **Categories:** {', '.join(design.error_handling.error_categories)}")
        lines.append(f"- **Strategy:** {design.error_handling.logging_strategy}")
        lines.append("")

        lines.append("## Testing Strategy")
        lines.append(f"- **Unit Testing:** {design.testing_strategy.unit_testing}")
        lines.append(f"- **Integration Testing:** {design.testing_strategy.integration_testing}")
        lines.append(f"- **Coverage Target:** {design.testing_strategy.test_coverage_target:.0%}")
        lines.append("")

        return "\n".join(lines)

    def _analyze_complexity(self, design: DesignDocument) -> str:
        """Analyze design complexity for task breakdown.
        
        Args:
            design: Design document to analyze
            
        Returns:
            Complexity analysis text
        """
        lines = []

        # Count components
        num_components = len(design.components)
        num_models = len(design.data_models)
        num_interfaces = len(design.interfaces)

        lines.append("# Complexity Analysis")
        lines.append("")
        lines.append(f"- **Components:** {num_components}")
        lines.append(f"- **Data Models:** {num_models}")
        lines.append(f"- **Interfaces:** {num_interfaces}")
        lines.append("")

        # Estimate complexity level
        total_items = num_components + num_models + num_interfaces
        if total_items < 5:
            complexity = "Low"
            recommendation = "Focus on 5-10 high-level tasks"
        elif total_items < 10:
            complexity = "Medium"
            recommendation = "Break down into 10-20 incremental tasks"
        else:
            complexity = "High"
            recommendation = "Create 20-30 detailed tasks with clear dependencies"

        lines.append(f"**Complexity Level:** {complexity}")
        lines.append(f"**Recommendation:** {recommendation}")
        lines.append("")

        # Identify key areas
        lines.append("**Key Implementation Areas:**")
        if num_models > 0:
            lines.append("- Data model implementation and validation")
        if num_interfaces > 0:
            lines.append("- Interface definitions and contracts")
        if num_components > 0:
            lines.append("- Component implementation with dependency injection")
        lines.append("- Error handling and logging")
        lines.append("- Comprehensive testing (unit, integration)")
        lines.append("- System integration and wiring")

        return "\n".join(lines)


    def _categorize_tasks(self, tasks: list[Task]) -> dict[str, list[Task]]:
        """Categorize tasks for better organization."""
        categories: dict[str, list[Task]] = {}

        for task in tasks:
            category = self._determine_task_category(task)
            if category not in categories:
                categories[category] = []
            categories[category].append(task)

        return categories
    def _parse_ai_response_to_tasks(
        self,
        ai_response: str,
        design: DesignDocument | None = None,
        base_tasks: TaskList | None = None,
    ) -> TaskList:
        """Parse AI response into a task list.

        This is a simplified parser. In a production system, you might want
        to use more sophisticated parsing or ask the AI to return structured JSON.
        """
        from datetime import datetime
        from ..models.enums import Priority

        # Extract title
        lines = ai_response.split("\n")
        title = (
            design.title + " - Implementation Tasks"
            if design
            else "Implementation Tasks"
        )
        for line in lines:
            if line.startswith("# "):
                title = line[2:].strip()
                break

        # Parse tasks from the response
        tasks = []
        current_task = None
        task_counter = 1

        for line in lines:
            line = line.strip()

            # Look for task headers (## or numbered items)
            if line.startswith("## ") or (
                line and line[0].isdigit() and (":" in line or "." in line)
            ):
                # Save previous task if exists
                if current_task:
                    tasks.append(current_task)

                # Extract task title
                if line.startswith("## "):
                    task_title = line[3:].strip()
                else:
                    # Handle numbered format like "1. Task Title" or "1: Task Title"
                    parts = line.split(":", 1) if ":" in line else line.split(".", 1)
                    if len(parts) > 1:
                        task_title = parts[1].strip()
                    else:
                        task_title = line

                # Create new task
                current_task = {
                    "id": f"TASK-{task_counter:03d}",
                    "title": task_title,
                    "description": "",
                    "acceptance_criteria": [],
                    "priority": Priority.MEDIUM,
                    "estimated_hours": 8,
                    "dependencies": [],
                }
                task_counter += 1

            elif current_task:
                # Parse task details
                if line.startswith("**Description:**") or line.startswith(
                    "Description:"
                ):
                    current_task["description"] = line.split(":", 1)[1].strip()
                elif line.startswith("**Priority:**") or line.startswith("Priority:"):
                    priority_text = line.split(":", 1)[1].strip().upper()
                    try:
                        current_task["priority"] = Priority(priority_text)
                    except ValueError:
                        current_task["priority"] = Priority.MEDIUM
                elif line.startswith("**Estimated Hours:**") or line.startswith(
                    "Estimated:"
                ):
                    try:
                        hours_text = line.split(":", 1)[1].strip()
                        current_task["estimated_hours"] = (
                            int("".join(filter(str.isdigit, hours_text))) or 8
                        )
                    except (ValueError, IndexError):
                        current_task["estimated_hours"] = 8
                elif line.startswith("- ") and "acceptance" in ai_response.lower():
                    # Look for acceptance criteria
                    current_task["acceptance_criteria"].append(line[2:].strip())
                elif line and not line.startswith("**") and not line.startswith("#"):
                    # Add to description if not empty and not a header
                    if current_task["description"]:
                        current_task["description"] += " " + line
                    else:
                        current_task["description"] = line

        # Add the last task
        if current_task:
            tasks.append(current_task)

        # Create Task objects
        task_objects = []
        for task_data in tasks:
            task = Task(
                id=task_data["id"],
                title=task_data["title"],
                description=task_data["description"]
                or f"Implement {task_data['title'].lower()}",
                acceptance_criteria=task_data["acceptance_criteria"]
                or [
                    f"GIVEN the implementation requirements WHEN {task_data['title'].lower()} is implemented THEN it SHALL meet all specified criteria",
                    "WHEN the task is completed THEN all tests SHALL pass",
                    "WHEN the implementation is reviewed THEN it SHALL meet code quality standards",
                ],
                priority=task_data["priority"],
                status=TaskStatus.NOT_STARTED,
                estimated_hours=task_data["estimated_hours"],
                dependencies=task_data["dependencies"],
                assigned_to="",
                created_at=datetime.now(),
                updated_at=datetime.now(),
            )
            task_objects.append(task)

        # If no tasks were parsed, create some default ones
        if not task_objects:
            task_objects = [
                Task(
                    id="TASK-001",
                    title="Set up project structure",
                    description="Initialize project structure and basic configuration",
                    acceptance_criteria=[
                        "GIVEN project requirements WHEN structure is created THEN all necessary directories exist",
                        "WHEN configuration is set up THEN project can be built successfully",
                    ],
                    priority=Priority.HIGH,
                    status=TaskStatus.NOT_STARTED,
                    estimated_hours=4,
                    dependencies=[],
                    assigned_to="",
                    created_at=datetime.now(),
                    updated_at=datetime.now(),
                ),
                Task(
                    id="TASK-002",
                    title="Implement core functionality",
                    description="Develop the main features as specified in the design",
                    acceptance_criteria=[
                        "GIVEN design specifications WHEN core features are implemented THEN they meet requirements",
                        "WHEN functionality is tested THEN all tests pass",
                    ],
                    priority=Priority.HIGH,
                    status=TaskStatus.NOT_STARTED,
                    estimated_hours=16,
                    dependencies=["TASK-001"],
                    assigned_to="",
                    created_at=datetime.now(),
                    updated_at=datetime.now(),
                ),
            ]

        return TaskList(
            title=title,
            version=base_tasks.version if base_tasks else "1.0",
            created_at=base_tasks.created_at if base_tasks else datetime.now(),
            design_reference=design.title if design else "",
            tasks=task_objects,
            total_estimated_hours=sum(task.estimated_hours for task in task_objects),
        )

    def _determine_task_category(self, task: Task) -> str:
        """Determine the category of a task."""
        title_lower = task.title.lower()

        if "data model" in title_lower or "validation" in title_lower:
            return "Data Models"
        elif "interface" in title_lower:
            return "Interfaces"
        elif "component" in title_lower:
            return "Components"
        elif "error" in title_lower:
            return "Error Handling"
        elif "test" in title_lower:
            return "Testing"
        elif "integrate" in title_lower:
            return "Integration"
        else:
            return "Other"

    def _get_status_marker(self, status: TaskStatus) -> str:
        """Get checkbox marker for task status."""
        if status == TaskStatus.NOT_STARTED:
            return " "
        elif status == TaskStatus.IN_PROGRESS:
            return "-"
        elif status == TaskStatus.COMPLETED:
            return "x"
        elif status == TaskStatus.FAILED:
            return "!"
        elif status == TaskStatus.BLOCKED:
            return "?"

        return " "  # type: ignore[unreachable]  # Safety fallback for unknown status

    def _extract_requirements_from_model(
        self, model: DataModel, design: DesignDocument
    ) -> list[str]:
        """Extract requirement references from data model."""
        refs = []

        # Look for model name in design overview
        if model.name.lower() in design.overview.lower():
            refs.append(f"Data requirements for {model.name}")

        # Add specific requirements based on model name
        model_name_lower = model.name.lower()
        if "user" in model_name_lower:
            refs.append("User data requirements")
        elif "session" in model_name_lower:
            refs.append("Session management requirements")
        else:
            refs.append(f"{model.name} data requirements")

        # Add generic data requirements
        refs.append("Data persistence requirements")

        # Add validation requirements if model has many fields
        if len(model.fields) > 3:
            refs.append("Data validation requirements")

        return refs

    def _extract_requirements_from_interface(
        self, interface: InterfaceSpec, design: DesignDocument
    ) -> list[str]:
        """Extract requirement references from interface."""
        refs = []

        # Look for interface purpose in description
        if "user" in interface.description.lower():
            refs.append("User management requirements")
        elif "data" in interface.description.lower():
            refs.append("Data management requirements")
        elif "api" in interface.description.lower():
            refs.append("API requirements")
        else:
            refs.append("Interface requirements")

        return refs

    def _extract_requirements_from_component(
        self, component: ComponentSpec, design: DesignDocument
    ) -> list[str]:
        """Extract requirement references from component."""
        refs = []

        # Look for component purpose in description
        desc_lower = component.description.lower()

        if "user" in desc_lower:
            refs.append("User management requirements")
        if "auth" in desc_lower:
            refs.append("Authentication requirements")
        if "data" in desc_lower:
            refs.append("Data management requirements")
        if "api" in desc_lower:
            refs.append("API requirements")

        # If no specific requirements found, add generic
        if not refs:
            refs.append(f"{component.name} functional requirements")

        return refs

    def _parse_feedback(self, feedback: str) -> dict[str, Any]:
        """Parse user feedback to understand requested changes."""
        feedback_lower = feedback.lower()
        add_tasks: list[str] = []
        remove_tasks: list[str] = []
        adjust_effort: dict[str, str] = {}

        refinements: dict[str, Any] = {
            "add_tasks": add_tasks,
            "modify_tasks": [],
            "remove_tasks": remove_tasks,
            "change_order": False,
            "adjust_effort": adjust_effort,
            "add_dependencies": {},
        }

        # Simple keyword-based parsing
        if "add" in feedback_lower and (
            "task" in feedback_lower or "more" in feedback_lower
        ):
            # Extract what to add (simplified)
            if "security" in feedback_lower:
                add_tasks.append("Security implementation task")
            if "documentation" in feedback_lower:
                add_tasks.append("Documentation task")
            if "testing" in feedback_lower:
                add_tasks.append("Additional testing task")

            # Generic addition if no specific type found
            if not add_tasks:
                add_tasks.append("Additional task based on feedback")

        if "remove" in feedback_lower:
            remove_tasks.append("Remove unnecessary tasks")

        if "effort" in feedback_lower or "time" in feedback_lower:
            if "increase" in feedback_lower or "more" in feedback_lower:
                adjust_effort["general"] = "increase effort"
            elif "decrease" in feedback_lower or "less" in feedback_lower:
                adjust_effort["general"] = "decrease effort"

        if "order" in feedback_lower or "sequence" in feedback_lower:
            refinements["change_order"] = True

        return refinements

    def _apply_refinements(
        self, task_list: TaskList, refinements: dict[str, Any]
    ) -> TaskList:
        """Apply refinements to task list."""
        # Create a copy of the task list
        refined_tasks = task_list.tasks.copy()
        refined_dependencies = task_list.dependencies.copy()
        refined_effort = task_list.estimated_effort.copy()

        # Add new tasks
        next_id = max(int(task.id) for task in refined_tasks) + 1
        for new_task_desc in refinements["add_tasks"]:
            new_task = Task(
                id=str(next_id),
                title=new_task_desc,
                description=f"Task added based on user feedback: {new_task_desc}",
                requirements_refs=["User feedback requirements"],
                subtasks=[],
                status=TaskStatus.NOT_STARTED,
                target_language="python",
                context_requirements=["User feedback context"],
                implementation_notes="Added based on user feedback",
            )
            refined_tasks.append(new_task)
            refined_effort[str(next_id)] = 5  # Default effort
            next_id += 1

        # Remove tasks (simplified - remove last task if requested)
        if refinements["remove_tasks"] and refined_tasks:
            removed_task = refined_tasks.pop()
            if removed_task.id in refined_effort:
                del refined_effort[removed_task.id]
            if removed_task.id in refined_dependencies:
                del refined_dependencies[removed_task.id]

        # Adjust effort estimates
        if "general" in refinements["adjust_effort"]:
            adjustment = refinements["adjust_effort"]["general"]
            for task_id in refined_effort:
                current_effort = refined_effort[task_id]
                if adjustment == "increase effort":
                    refined_effort[task_id] = min(20, int(current_effort * 1.3))
                elif adjustment == "decrease effort":
                    refined_effort[task_id] = max(1, int(current_effort * 0.8))

        return TaskList(
            tasks=refined_tasks,
            dependencies=refined_dependencies,
            estimated_effort=refined_effort,
            version=task_list.version,
            approved=False,
        )

    def _increment_version(self, version: str) -> str:
        """Increment version number."""
        try:
            parts = version.split(".")
            if len(parts) >= 2:
                minor = int(parts[1]) + 1
                return f"{parts[0]}.{minor}"
            else:
                major = int(parts[0])
                return f"{major}.1"
        except (ValueError, IndexError):
            return "1.1"
