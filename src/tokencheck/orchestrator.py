from __future__ import annotations

from uuid import uuid4

from tokencheck import __version__
from tokencheck.artifacts import ArtifactStore
from tokencheck.domain import (
    FailedInteractionRecord,
    FailureStage,
    GenerationParameters,
    InteractionRecord,
    Message,
    TokenMeasurement,
    WorkflowStatus,
)
from tokencheck.generation.base import LocalGenerator
from tokencheck.hashing import canonical_json
from tokencheck.storage.repository import InteractionRepository


class InteractionOrchestrator:
    def __init__(
        self,
        repository: InteractionRepository,
        artifacts: ArtifactStore,
        generator: LocalGenerator,
        code_version: str = __version__,
    ) -> None:
        self.repository = repository
        self.artifacts = artifacts
        self.generator = generator
        self.code_version = code_version

    def run(
        self,
        messages: tuple[Message, ...],
        parameters: GenerationParameters | None = None,
        client_request_id: str | None = None,
    ) -> InteractionRecord:
        if not any(message.role == "user" for message in messages):
            raise ValueError("interaction requires at least one user message")
        parameters = parameters or GenerationParameters()
        request_id = client_request_id or str(uuid4())
        existing = self.repository.get_by_request_id(request_id)
        if existing is not None:
            if (
                existing.messages != messages
                or existing.parameters != parameters
                or existing.model != self.generator.identity
            ):
                raise ValueError(
                    "client_request_id already exists with different interaction data"
                )
            return existing

        failed = self.repository.get_failure_by_request_id(request_id)
        if failed is not None:
            if (
                failed.messages != messages
                or failed.parameters != parameters
                or failed.model != self.generator.identity
            ):
                raise ValueError(
                    "client_request_id already exists with different interaction data"
                )
            raise InteractionExecutionError(failed)

        tokenizer = self.generator.tokenizer
        try:
            prompt = tokenizer.encode_prompt(messages)
        except Exception as error:
            self._record_failure(
                request_id, messages, parameters, FailureStage.TOKENIZATION, error
            )
        try:
            generation = self.generator.generate(messages, prompt, parameters)
            if generation.input_token_ids != prompt.token_ids:
                raise ValueError(
                    "generator consumed token IDs different from tokenized prompt"
                )
        except Exception as error:
            self._record_failure(
                request_id, messages, parameters, FailureStage.GENERATION, error
            )

        prompt_payload = canonical_json(
            {
                "messages": [message.model_dump(mode="json") for message in messages],
                "serialized_text": prompt.serialized_text,
                "token_ids": prompt.token_ids,
                "tokenizer": tokenizer.identity.model_dump(mode="json"),
            }
        )
        prompt_hash = self.artifacts.put_text(prompt_payload)
        response_hash = self.artifacts.put_text(generation.response)
        visible_input = "".join(message.content for message in messages)
        tokens = TokenMeasurement(
            tokenizer=tokenizer.identity,
            user_text_tokens=prompt.user_text_tokens,
            system_tokens=prompt.system_tokens,
            history_tokens=prompt.history_tokens,
            context_tokens=prompt.context_tokens,
            serialized_input_tokens=len(generation.input_token_ids),
            output_tokens=len(generation.output_token_ids),
            total_tokens=len(generation.input_token_ids) + len(generation.output_token_ids),
            tokens_per_second=(
                len(generation.output_token_ids) / (generation.latency_ms / 1000)
                if generation.latency_ms > 0
                else 0.0
            ),
            special_tokens=prompt.special_tokens,
            characters_in=len(visible_input),
            characters_out=len(generation.response),
            bytes_in=len(visible_input.encode("utf-8")),
            bytes_out=len(generation.response.encode("utf-8")),
            context_window=tokenizer.context_window,
            truncated=prompt.truncated,
            truncation_policy=prompt.truncation_policy,
        )
        record = InteractionRecord(
            client_request_id=request_id,
            status=WorkflowStatus.GENERATED,
            messages=messages,
            model=self.generator.identity,
            parameters=parameters,
            generation=generation,
            tokens=tokens,
            prompt_artifact_sha256=prompt_hash,
            response_artifact_sha256=response_hash,
            code_version=self.code_version,
        )
        return self.repository.save(record)

    def _record_failure(
        self,
        request_id: str,
        messages: tuple[Message, ...],
        parameters: GenerationParameters,
        stage: FailureStage,
        error: Exception,
    ) -> None:
        record = FailedInteractionRecord(
            client_request_id=request_id,
            stage=stage,
            messages=messages,
            model=self.generator.identity,
            parameters=parameters,
            error_type=type(error).__name__,
            error_message=str(error),
            code_version=self.code_version,
        )
        self.repository.save_failure(record)
        raise InteractionExecutionError(record) from error


class InteractionExecutionError(RuntimeError):
    def __init__(self, record: FailedInteractionRecord) -> None:
        self.record = record
        super().__init__(
            f"{record.stage.value} failed with {record.error_type}: {record.error_message}"
        )
