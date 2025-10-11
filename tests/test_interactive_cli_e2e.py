import os
import shutil
import tempfile
from unittest.mock import MagicMock, patch, AsyncMock

import pytest
from typer.testing import CliRunner

from dev_agent.cli.main import app
from dev_agent.models.enums import PhaseType

class TestEnhancedCLIEndToEnd:
    """End-to-end tests for the EnhancedCLI."""

    def setup_method(self):
        """Set up a temporary project directory for each test."""
        self.temp_dir = tempfile.mkdtemp()
        self.project_path = os.path.join(self.temp_dir, "test_project")
        os.makedirs(self.project_path)
        with open(os.path.join(self.project_path, "main.py"), "w") as f:
            f.write("print('hello world')")

    def teardown_method(self):
        """Clean up the temporary directory after each test."""
        shutil.rmtree(self.temp_dir)

    def test_happy_path_full_workflow(self):
        """Test the full, successful workflow using the EnhancedCLI."""
        runner = CliRunner()

        inputs = [
            f"init {self.project_path}",
            "run",
            "exit"
        ]

        # We patch WorkflowManager in the module where it's defined and imported from.
        with patch('dev_agent.workflow.workflow_manager.WorkflowManager') as mock_workflow_manager_class, \
             patch('rich.prompt.Prompt.ask', side_effect=inputs) as mock_prompt_ask, \
             patch('rich.prompt.Confirm.ask', return_value=True) as mock_confirm_ask:

            mock_workflow_instance = MagicMock()
            mock_workflow_instance.start_new_project = MagicMock() # Sync mock for init

            async def mock_execute_workflow():
                # Simulate the workflow calling back to the CLI to ask for approval
                mock_workflow_instance.cli_interface.request_approval("Spec", "specification")
                mock_workflow_instance.cli_interface.request_approval("Design", "design")
                mock_workflow_instance.cli_interface.request_approval("Tasks", "tasks")
                return True

            mock_workflow_instance.execute_complete_workflow = AsyncMock(side_effect=mock_execute_workflow)

            # This side_effect function is called when `WorkflowManager(...)` is instantiated.
            def workflow_creator(cli_interface, embedding_client=None):
                mock_workflow_instance.cli_interface = cli_interface
                return mock_workflow_instance

            mock_workflow_manager_class.side_effect = workflow_creator

            # We need to patch the init_command because it is not async
            with patch('dev_agent.cli.enhanced_cli.EnhancedCLI.init_command') as mock_init_command:
                result = runner.invoke(app, [], catch_exceptions=False)

        assert result.exit_code == 0
        output = result.stdout

        # Check that the prompts were called as expected
        assert mock_prompt_ask.call_count == len(inputs)
        assert mock_confirm_ask.call_count == 3  # For spec, design, and tasks

        # Check that the workflow methods were called
        mock_init_command.assert_called_once()
        mock_workflow_instance.execute_complete_workflow.assert_called_once()

        # Check for key phrases in the output
        assert "Project initialized" in output
        assert "Generated Specification" in output
        assert "Generated Design" in output
        assert "Generated Tasks" in output
        assert "Workflow completed successfully!" in output
        assert "Goodbye!" in output

    def test_rejection_path_workflow(self):
        """Test a workflow where the user rejects a document, then approves."""
        runner = CliRunner()

        inputs = [
            f"init {self.project_path}",
            "run",
            "n",  # Reject specification
            "y",  # Approve regenerated specification
            "y",  # Approve design
            "y",  # Approve tasks
            "exit"
        ]

        with patch('dev_agent.workflow.workflow_manager.WorkflowManager') as mock_workflow_manager_class, \
             patch('rich.prompt.Prompt.ask', side_effect=inputs) as mock_prompt_ask, \
             patch('rich.prompt.Confirm.ask', side_effect=[False, True, True, True]) as mock_confirm_ask:

            mock_workflow_instance = MagicMock()
            mock_workflow_instance.start_new_project = MagicMock()

            async def mock_execute_workflow():
                # The CLI will call request_approval multiple times.
                # The side_effect on Confirm.ask will handle the sequence of responses.
                spec_approved = mock_workflow_instance.cli_interface.request_approval("Spec 1", "specification")
                if not spec_approved:
                    # Simulate regeneration and re-approval
                    spec_approved = mock_workflow_instance.cli_interface.request_approval("Spec 2", "specification")

                if not spec_approved: return False

                design_approved = mock_workflow_instance.cli_interface.request_approval("Design", "design")
                if not design_approved: return False

                tasks_approved = mock_workflow_instance.cli_interface.request_approval("Tasks", "tasks")
                if not tasks_approved: return False

                return True

            mock_workflow_instance.execute_complete_workflow = AsyncMock(side_effect=mock_execute_workflow)

            def workflow_creator(cli_interface, embedding_client=None):
                mock_workflow_instance.cli_interface = cli_interface
                return mock_workflow_instance

            mock_workflow_manager_class.side_effect = workflow_creator

            with patch('dev_agent.cli.enhanced_cli.EnhancedCLI.init_command'):
                result = runner.invoke(app, [], catch_exceptions=False)

        assert result.exit_code == 0
        assert mock_confirm_ask.call_count == 4 # 2 for spec, 1 for design, 1 for tasks
        assert "Workflow completed successfully!" in result.stdout

    def test_manual_phase_workflow(self):
        """Test a workflow where the user manually transitions through each phase."""
        runner = CliRunner()

        inputs = [
            f"init {self.project_path}",
            "phase indexing",
            "phase specification",
            "y", # Approve spec
            "phase design",
            "y", # Approve design
            "phase implementation",
            "y", # Approve tasks
            "exit"
        ]

        with patch('dev_agent.workflow.workflow_manager.WorkflowManager') as mock_workflow_manager_class, \
             patch('rich.prompt.Prompt.ask', side_effect=inputs) as mock_prompt_ask, \
             patch('rich.prompt.Confirm.ask', return_value=True) as mock_confirm_ask:

            mock_workflow_instance = MagicMock()
            mock_workflow_instance.start_new_project = MagicMock()

            # Mock the individual phase transitions
            async def mock_transition_to_phase(phase):
                if phase == PhaseType.SPECIFICATION:
                    mock_workflow_instance.cli_interface.request_approval("Spec", "specification")
                elif phase == PhaseType.DESIGN:
                    mock_workflow_instance.cli_interface.request_approval("Design", "design")
                elif phase == PhaseType.IMPLEMENTATION:
                    mock_workflow_instance.cli_interface.request_approval("Tasks", "tasks")
                return True

            mock_workflow_instance.transition_to_phase = AsyncMock(side_effect=mock_transition_to_phase)

            def workflow_creator(cli_interface, embedding_client=None):
                mock_workflow_instance.cli_interface = cli_interface
                return mock_workflow_instance

            mock_workflow_manager_class.side_effect = workflow_creator

            with patch('dev_agent.cli.enhanced_cli.EnhancedCLI.init_command'):
                result = runner.invoke(app, [], catch_exceptions=False)

        assert result.exit_code == 0
        assert mock_workflow_instance.transition_to_phase.call_count == 4
        assert mock_confirm_ask.call_count == 3
        assert "Successfully transitioned to Indexing phase" in result.stdout
        assert "Successfully transitioned to Specification phase" in result.stdout
        assert "Successfully transitioned to Design phase" in result.stdout
        assert "Successfully transitioned to Implementation phase" in result.stdout