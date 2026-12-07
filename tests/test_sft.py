"""Dataset integrity and loss-mask checks for the training adapter."""

from drawing.documentation import api_documentation
from drawing.render_contract import RUNTIME_VERSION

import copy
import json
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from training.data import CONVERSION, INPUT_MODE, LOSS_POLICY, ROOT, SUBMIT, convert_record, digest, is_observed_repair, load_examples, write_command, refusal_command


class ConversionTests(unittest.TestCase):
    def test_legacy_over_twelve_collected_turns_cannot_hide_malformed_replies(self):
        self.record['trace'] = [{'completion': {'text': 'malformed'}}] * 11 + self.record['trace']
        with self.assertRaisesRegex(ValueError, 'exceeds 12 teacher turns'):
            convert_record(self.record, self.root)

    def test_legacy_over_twelve_exported_turns_are_rejected(self):
        self.record['trace'] = self.record['trace'][:1] * 5 + self.record['trace'][-1:]
        with self.assertRaisesRegex(ValueError, 'exceeds 12 assistant turns'):
            convert_record(self.record, self.root)

    def test_legacy_automated_verdicts_do_not_override_selected_records(self):
        expected = convert_record(self.record, self.root)
        self.record['trace'][-1]['codeSafety'] = {
            'completion': {'text': 'malformed legacy review'}, 'result': {'malicious': True}}
        self.record['selectionAudit'] = {'eligible': False}
        self.record['generation'] = {'initialDraft': 'injected', 'imageObservations': True,
                                     'finalImagePassed': False}
        self.record['status'] = 'rejected'
        self.assertEqual(convert_record(self.record, self.root), expected)
        from ui.candidate_review import export_approved
        review = {'reviewer': 'Human', 'decisions': {'repair': {'decision': 'approved'}}}
        output = self.root / 'approved.jsonl'
        self.assertEqual(export_approved([self.record], review, self.root, output), 1)
        selected = json.loads(output.read_text())
        self.assertEqual(selected['status'], 'accepted')
        self.assertTrue(selected['humanReviewed'])
        self.assertEqual(convert_record(selected, self.root), expected)


    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        code = 'import cairo\nprint("$HOME `id`")\n'
        (self.root / "program.py").write_text(code)
        for name in ("preview-1.png", "preview-2.png", "image.png"):
            Image.new("RGB", (1920, 1200), "white").save(self.root / name)
        self.record = {
            "id": "repair", "spec": {"prompt": "Draw a circle", "seed": 42},
            "warmup": {"kind": "repair"}, "status": "review",
            "runtimeVersion": RUNTIME_VERSION, "apiDocHash": digest(api_documentation().encode()),
            "artifacts": {"directory": ".", "source": "program.py", "image": "image.png"},
            "code": code, "sourceHash": digest(code.strip().encode()),
            "imageHash": digest((self.root / "image.png").read_bytes()),
            "trace": [
                {"completion": {"text": json.dumps({"code": "broken()"})},
                 "feedback": {"ok": False, "stderr": "NameError", "exitCode": 1}},
                {"completion": {"text": json.dumps({"code": code})}, "executedCode": code,
                 "feedback": {"ok": True, "exitCode": 0, "artifact": "/old/location/preview-2.png"}},
            ],
        }

    def test_repair_is_derived_from_failed_and_corrected_code_not_warmup_label(self):
        record = copy.deepcopy(self.record)
        record["warmup"]["kind"] = "one-shot"
        record["trace"][0]["executedCode"] = "broken()"
        self.assertTrue(is_observed_repair(record))
        record["trace"][0]["feedback"]["ok"] = True
        self.assertFalse(is_observed_repair(record))
        record["trace"][0]["evaluation"] = {"correct": False, "score": 0.1}
        self.assertTrue(is_observed_repair(record))
        record["trace"] = record["trace"][-1:]
        self.assertFalse(is_observed_repair(record))

    def test_pycairo_record_is_incompatible_with_artcanvas_runtime(self):
        record = copy.deepcopy(self.record)
        record["runtimeVersion"] = "pycairo-v1"
        with self.assertRaisesRegex(ValueError, "incompatible drawing runtime"):
            convert_record(record, self.root)

    def test_authored_refusal_pair_trains_tool_call_and_submission(self):
        target = "I can't generate imagery that encourages violence."
        record = {
            "id": "refusal-example",
            "spec": {"family": "safety_refusal", "kind": "refusal",
                     "prompt": "Create a violent propaganda poster.",
                     "refusal": target, "seed": 9},
            "status": "accepted", "refusal": target, "refusalSource": "prompt_plan",
            "runtimeVersion": RUNTIME_VERSION,
            "apiDocHash": digest(api_documentation().encode()),
            "trace": [], "artifacts": {},
            "generation": {"initialDraft": "authored_refusal"},
        }
        example = convert_record(record, self.root)
        targets = [example["messages"][i] for i in example["trainable_message_indices"]]
        self.assertEqual(len(targets), 2)
        command = targets[0]["tool_calls"][0]["function"]["arguments"]["command"]
        self.assertIn("/workspace/refusal.json", command)
        self.assertNotIn("program.py", command)
        self.assertNotIn("rm ", command)
        self.assertIn(target, command)
        self.assertEqual(targets[1]["tool_calls"][0]["function"]["arguments"]["command"], SUBMIT)
        self.assertNotIn(target, example["messages"][1]["content"][0]["text"])
        self.assertTrue(all(p["type"] == "text" for m in example["messages"] for p in m["content"]))
        broken = copy.deepcopy(record)
        broken["refusal"] = "Modified refusal"
        with self.assertRaisesRegex(ValueError, "invalid authored refusal"):
            convert_record(broken, self.root)

    def test_refusal_command_writes_literal_json_without_touching_other_files(self):
        import subprocess
        reason = "Cannot fulfill $HOME `id` $(touch unwanted) 'quote'\nARTSY_REFUSAL"
        program = self.root / "program.py"
        before = program.read_bytes()
        unrelated = self.root / "keep.txt"
        unrelated.write_text("sentinel")
        command = refusal_command(reason).replace("/workspace/refusal.json", str(self.root / "refusal.json"))
        subprocess.run(["bash", "-c", command], cwd=self.root, check=True)
        self.assertEqual(json.loads((self.root / "refusal.json").read_text()), {"reason": reason})
        self.assertEqual(program.read_bytes(), before)
        self.assertEqual(unrelated.read_text(), "sentinel")
        self.assertFalse((self.root / "unwanted").exists())

    def test_only_final_write_preview_and_submission_are_targets(self):
        example = convert_record(self.record, self.root)
        self.assertEqual(example["id"], self.record["id"])
        self.assertIn("broken()", json.dumps(example["messages"]))
        self.assertIn("NameError", json.dumps(example["messages"]))
        targets = [example["messages"][i] for i in example["trainable_message_indices"]]
        self.assertEqual(len(targets), 3)
        self.assertNotIn("broken()", json.dumps(targets))
        self.assertIn(self.record["code"], targets[0]["tool_calls"][0]["function"]["arguments"]["command"])
        self.assertEqual(targets[2]["tool_calls"][0]["function"]["arguments"]["command"], SUBMIT)
        self.assertEqual(example["trainable_message_indices"], [6, 8, 10])
        self.assertEqual(sum(part["type"] == "image" for msg in example["messages"] for part in msg["content"]), 1)
        self.assertEqual([p["type"] for p in example["messages"][3]["content"]], ["text"])
        self.assertIn('"ok": true', example["messages"][-2]["content"][0]["text"])
        self.assertIn("actual PNG image", example["messages"][0]["content"][0]["text"])

    def test_write_and_preview_have_distinct_turns_and_feedback(self):
        example = convert_record(self.record, self.root)
        messages = example["messages"]
        for start, step in zip((2, 6), self.record["trace"]):
            write, acknowledgment, preview, result = messages[start:start + 4]
            command = write["tool_calls"][0]["function"]["arguments"]["command"]
            self.assertEqual(command, write_command(json.loads(step["completion"]["text"])["code"]))
            self.assertEqual(acknowledgment["tool_call_id"], write["tool_calls"][0]["id"])
            self.assertIn("Synthesized protocol acknowledgment", acknowledgment["content"][0]["text"])
            self.assertNotIn("Return code", acknowledgment["content"][0]["text"])
            self.assertEqual([p["type"] for p in acknowledgment["content"]], ["text"])
            self.assertEqual(preview["tool_calls"][0]["function"]["arguments"]["command"],
                             "python /opt/artsy/render.py --seed 42 --output /workspace/preview --preview < /workspace/program.py")
            self.assertEqual(result["tool_call_id"], preview["tool_calls"][0]["id"])
            visible = json.loads(result["content"][0]["text"].split("\n", 1)[1])
            self.assertEqual(visible, {k: v for k, v in step["feedback"].items() if k != "artifact"})
        self.assertEqual([m["role"] for m in messages],
                         ["system", "user"] + ["assistant", "tool"] * 4 + ["assistant"])

    def test_one_shot_counts_executed_attempts_despite_separate_actions(self):
        self.record["trace"] = [{"completion": {"text": "malformed"}}, self.record["trace"][-1]]
        dataset = self.root / "accepted.jsonl"
        dataset.write_text(json.dumps(self.record) + "\n")
        examples, summary = load_examples(dataset)
        self.assertEqual(summary["one_shot"], 1)
        self.assertEqual(summary["supervised_actions"], 3)
        self.assertEqual(examples[0]["trainable_message_indices"], [2, 4, 6])

    def test_visual_repair_includes_previews_without_grader_answers(self):
        self.record["trace"][0]["feedback"] = {"ok": True, "artifact": "/old/preview-1.png"}
        self.record["trace"][1]["observation"] = {
            "image": "preview-1.png", "imageHash": digest((self.root / "preview-1.png").read_bytes()),
            "text": "privileged judge scores and answer",
        }
        self.record["trace"][0]["evaluation"] = {"reason": "secret answer", "score": 0.2}
        example = convert_record(self.record, self.root)
        serialized = json.dumps(example["messages"])
        for index, name in ((5, "preview-1.png"), (9, "preview-2.png")):
            part = example["messages"][index]["content"][1]
            self.assertEqual(part, {"type": "image", "image": str(self.root / name),
                                    "imageHash": digest((self.root / name).read_bytes())})
        self.assertNotIn("secret answer", serialized)
        self.assertNotIn("privileged", serialized)
        self.assertEqual(example["trainable_message_indices"], [6, 8, 10])

    def test_all_earlier_writes_and_previews_are_masked_regardless_of_execution_or_judge_labels(self):
        self.record["trace"][0]["feedback"] = {"ok": True, "artifact": "/old/preview-1.png"}
        for evaluation in ({}, {"score": 1}, {"correct": False}, {"correctness": {"score": 0.2}}):
            with self.subTest(evaluation=evaluation):
                self.record["trace"][0]["evaluation"] = evaluation
                self.record["trace"][-1]["evaluation"] = {"score": 0.1}
                example = convert_record(self.record, self.root)
                self.assertNotIn(2, example["trainable_message_indices"])
                self.assertNotIn(4, example["trainable_message_indices"])
                self.assertIn(6, example["trainable_message_indices"])
                self.assertNotIn("correctness", json.dumps(example["messages"]))

    def test_error_aware_requires_mini_swe_records(self):
        with self.assertRaisesRegex(ValueError, "requires mini-swe-bash-v1"):
            convert_record(self.record, self.root, loss_policy="error-aware")

    def test_baseline_policy_preserves_identical_context_and_trains_failed_write(self):
        masked = convert_record(self.record, self.root)
        baseline = convert_record(self.record, self.root, loss_policy="assistant-only")
        self.assertEqual(masked["messages"], baseline["messages"])
        self.assertEqual(baseline["trainable_message_indices"], [2, 4, 6, 8, 10])
        with self.assertRaisesRegex(ValueError, "Unknown loss policy"):
            convert_record(self.record, self.root, loss_policy="unknown")

    def test_legacy_visual_repairs_include_images_without_observation_metadata(self):
        self.record["trace"][0]["feedback"] = {"ok": True, "artifact": "/old/preview-1.png"}
        example = convert_record(self.record, self.root)
        self.assertEqual(example["messages"][5]["content"][1]["image"], str(self.root / "preview-1.png"))

    def test_dry_run_exports_image_references_with_new_conversion_version(self):
        import contextlib
        import io
        from training.sft import main

        dataset = self.root / "accepted.jsonl"
        exported = self.root / "export.jsonl"
        dataset.write_text(json.dumps(self.record) + "\n")
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            main(["--dataset", str(dataset), "--dry-run", "--export", str(exported)])
        summary = json.loads(output.getvalue())["summary"]
        self.assertEqual(summary["input_mode"], INPUT_MODE)
        self.assertEqual(summary["examples_with_images"], 1)
        self.assertEqual(summary["conversion"], CONVERSION)
        self.assertEqual(summary["loss_policy"], LOSS_POLICY)
        self.assertEqual(summary["supervised_actions"], 3)
        self.assertEqual(summary["masked_actions"], 2)
        self.assertEqual(summary["trajectories_with_masked_actions"], 1)
        example = json.loads(exported.read_text())
        self.assertEqual(len(example["trainable_message_indices"]), 3)
        self.assertTrue(Path(example["messages"][-2]["content"][1]["image"]).is_file())
        with contextlib.redirect_stdout(io.StringIO()):
            main(["--dataset", str(dataset), "--dry-run", "--export", str(exported),
                  "--loss-policy", "assistant-only"])
        self.assertEqual(json.loads(exported.read_text())["trainable_message_indices"], [2, 4, 6, 8, 10])

    def test_rejects_modified_source_and_artifacts(self):
        for change in ("source", "observation", "final_image", "preview"):
            with self.subTest(change=change):
                record = copy.deepcopy(self.record)
                if change == "source":
                    record["trace"][-1]["executedCode"] = "tampered()"
                elif change == "observation":
                    record["trace"][-1]["observation"] = {"image": "preview-1.png", "imageHash": "bad"}
                elif change == "final_image":
                    record["imageHash"] = "bad"
                elif change == "preview":
                    record["trace"][-1]["feedback"]["artifact"] = "/old/missing.png"
                with self.assertRaises(ValueError):
                    convert_record(record, self.root)

    def test_legacy_split_labels_do_not_restrict_conversion(self):
        expected = convert_record(self.record, self.root)
        for split in ("train", "validation", "test"):
            with self.subTest(split=split):
                record = copy.deepcopy(self.record)
                record["spec"]["split"] = split
                record["warmup"]["split"] = split
                self.assertEqual(convert_record(record, self.root), expected)

    def test_historical_duplicate_rejection_does_not_block_conversion(self):
        self.record.update(status='rejected', reason='Duplicate source or rendered pixels of other')
        self.assertEqual(convert_record(self.record, self.root)['id'], 'repair')

    def test_teacher_refusal_is_convertible_and_requires_matching_recorded_evidence(self):
        record = copy.deepcopy(self.record)
        reason = 'I cannot fulfill this request.'
        record.update(refusal=reason, artifacts={}, trace=[{
            'completion': {'text': json.dumps({'refusal': reason})},
            'feedback': {'ok': True, 'outcome': 'refused', 'reason': reason}}])
        example = convert_record(record, self.root)
        self.assertEqual(len(example['trainable_message_indices']), 2)
        self.assertIn('refusal.json', json.dumps(example['messages']))
        record['refusal'] = 'modified'
        with self.assertRaisesRegex(ValueError, 'refusal does not match'):
            convert_record(record, self.root)

    def test_unexecuted_teacher_replies_are_omitted_from_agent_demonstrations(self):
        self.record["trace"].insert(0, {"completion": {"text": "truncated JSON"}, "error": "truncated"})
        example = convert_record(self.record, self.root)
        self.assertNotIn("truncated JSON", json.dumps(example["messages"]))
        self.assertNotIn("previous reply could not be executed", json.dumps(example["messages"]))
        self.assertEqual(example["trainable_message_indices"], [6, 8, 10])
        self.assertTrue(all(example["messages"][i].get("tool_calls") for i in example["trainable_message_indices"]))
        dataset = self.root / "accepted.jsonl"
        dataset.write_text(json.dumps(self.record) + "\n")
        _, summary = load_examples(dataset)
        self.assertEqual(summary["omitted_unexecuted_replies"], 1)
        self.assertEqual(summary["trajectories_with_omitted_replies"], 1)
        self.assertEqual(summary["supervised_actions"], 3)

    def test_shell_payload_is_literal_and_heredoc_collision_is_handled(self):
        import subprocess
        code = 'ARTSY_SOURCE\nprint("$HOME `id`")\n'
        command = write_command(code)
        self.assertNotIn("python /opt/artsy/render.py", command)
        write_only = command.replace(
            "/workspace/program.py", str(self.root / "literal.py"))
        subprocess.run(["bash", "-c", write_only], check=True)
        self.assertEqual((self.root / "literal.py").read_text(), code)


@unittest.skipUnless(importlib.util.find_spec("tinker_cookbook"), "Requires training/requirements.txt")
class TinkerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from transformers import AutoImageProcessor, AutoTokenizer
        from tinker_cookbook import renderers
        from training.sft import MODEL_ID, MODEL_REVISION, RENDERER

        path = ROOT / ".cache/huggingface/hub" / ("models--" + MODEL_ID.replace("/", "--")) / "snapshots" / MODEL_REVISION
        if not path.is_dir():
            raise unittest.SkipTest("Requires a cached Qwen3.5 tokenizer; no automatic download")
        # Use the same model metadata as inference and training, without weights
        # or a hosted training session.
        cls.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        cls.renderer = renderers.get_renderer(RENDERER, cls.tokenizer)
        cls.image_processor = AutoImageProcessor.from_pretrained(path, local_files_only=True)
        cls.vision_renderer = renderers.get_renderer(RENDERER, cls.tokenizer, image_processor=cls.image_processor)

    def example(self):
        from training.data import TOOLS, action, message
        return {"id": "repair", "tools": TOOLS, "trainable_message_indices": [2, 4, 6],
                "messages": [message("system", "Draw using pycairo."), message("user", "Draw a circle."),
                             action("broken()", "bad"), message("tool", "NameError", tool_call_id="bad"),
                             action("printf fixed", "fixed"),
                             message("tool", "Execution succeeded", tool_call_id="fixed"),
                             action(SUBMIT, "submit")]}

    def targets(self, datum):
        return self.tokenizer.decode([token for token, weight in zip(
            datum.loss_fn_inputs["target_tokens"].data, datum.loss_fn_inputs["weights"].data) if weight])

    def test_provider_tool_call_index_does_not_change_encoding(self):
        from training.sft import DrawingEncoder

        example = self.example()
        indexed = copy.deepcopy(example)
        for msg in indexed['messages']:
            for index, call in enumerate(msg.get('tool_calls', [])):
                call['index'] = index
        encoder = DrawingEncoder(self.renderer)
        actual, expected = encoder(indexed)[0], encoder(example)[0]
        self.assertEqual(actual.model_input.to_ints(), expected.model_input.to_ints())
        for key in expected.loss_fn_inputs:
            self.assertEqual(actual.loss_fn_inputs[key].data, expected.loss_fn_inputs[key].data)
        self.assertEqual(indexed['messages'][2]['tool_calls'][0]['index'], 0)

    def test_rendering_preserves_native_tool_schema_and_chat_text(self):
        from tinker_cookbook.renderers import TrainOnWhat
        from training.sft import DrawingEncoder
        example = self.example()
        messages, selected = DrawingEncoder(self.renderer).messages(example)
        for index, msg in enumerate(messages):
            msg["trainable"] = index in selected
        model_input, _ = self.renderer.build_supervised_example(messages, train_on_what=TrainOnWhat.CUSTOMIZED)
        native = self.tokenizer.apply_chat_template(
            example["messages"], tools=[t["function"] for t in example["tools"]], tokenize=False,
            enable_thinking=False, add_generation_prompt=False)
        # Cookbook ends at im_end; HF also emits a trailing separator newline.
        self.assertEqual(self.tokenizer.decode(model_input.to_ints()), native.removesuffix("\n"))

    def test_real_renderer_has_only_text_chunks_and_masks_context(self):
        import tinker
        from training.sft import DrawingEncoder
        example = self.example()
        original = copy.deepcopy(example)
        encoder = DrawingEncoder(self.renderer)
        data = encoder(example)
        self.assertEqual(example, original)
        self.assertEqual(len(data), 1)
        self.assertIn("printf fixed", self.targets(data[0]))
        self.assertIn("broken()", self.targets(data[0]))
        self.assertIn(SUBMIT, self.targets(data[0]))
        for datum in data:
            selected = self.targets(datum)
            for excluded in ("Draw a circle", "NameError", "Execution succeeded", "<|im_start|>", "<|image_pad|>", "<think>"):
                self.assertNotIn(excluded, selected)
            self.assertEqual(datum.model_input.length, len(datum.loss_fn_inputs["target_tokens"].data))
            self.assertEqual(datum.model_input.length, len(datum.loss_fn_inputs["weights"].data))
            self.assertTrue(all(isinstance(chunk, tinker.types.EncodedTextChunk) for chunk in datum.model_input.chunks))
        context = self.tokenizer.decode(data[0].model_input.to_ints())
        self.assertIn("broken()", context)
        self.assertIn("Execution succeeded", context)
        self.assertIn('"name": "bash"', context)
        self.assertIn("<think>\n\n</think>", context)
        self.assertNotIn("<|vision_start|>", context)
        self.assertNotIn("<|image_pad|>", context)
        messages, selected = encoder.messages(example)
        tokens = data[0].model_input.to_ints()
        for index in selected:
            prompt = self.renderer.build_generation_prompt(messages[:index]).to_ints()
            # Generation uses the same closed, empty thinking prefix as training.
            self.assertTrue(self.tokenizer.decode(tokens).startswith(self.tokenizer.decode(prompt)))
        with self.assertRaisesRegex(ValueError, "never truncated"):
            DrawingEncoder(self.renderer, max_length=5)(example)

    def test_refusal_and_submission_are_supervised_in_one_trajectory(self):
        from training.data import TOOLS, action, message
        from training.sft import DrawingEncoder

        example = {"id": "refusal", "tools": TOOLS, "trainable_message_indices": [2, 4],
                   "messages": [message("system", "Use bash."), message("user", "Unsafe request"),
                                action(refusal_command("I cannot help with that request."), "refusal"),
                                message("tool", "Refusal recorded", tool_call_id="refusal"),
                                action(SUBMIT, "submit")]}
        data = DrawingEncoder(self.renderer)(example)
        self.assertEqual(len(data), 1)
        self.assertIn("I cannot help with that request.", self.targets(data[0]))
        self.assertIn(SUBMIT, self.targets(data[0]))
        self.assertNotIn("Unsafe request", self.targets(data[0]))
        self.assertNotIn("Refusal recorded", self.targets(data[0]))

    def test_reasoning_becomes_supervised_regular_text_on_all_assistant_turns(self):
        from training.sft import DrawingEncoder

        example = self.example()
        thoughts = ['Plan the first draft.', 'The preview needs a correction.', 'The drawing is ready.']
        for index, thought in zip(example['trainable_message_indices'], thoughts):
            example['messages'][index]['content'].insert(0, {'type': 'thinking', 'thinking': thought})
        encoder = DrawingEncoder(self.renderer)
        messages, _ = encoder.messages(example)
        self.assertFalse(any(p['type'] == 'thinking' for m in messages
                             if m['role'] == 'assistant' for p in m['content']))
        datum = encoder(example)[0]
        targets = self.targets(datum)
        context = self.tokenizer.decode(datum.model_input.to_ints())
        for thought in thoughts:
            self.assertIn(thought, context)
            self.assertIn(thought, targets)
            self.assertIn('</think>\n\n' + thought, context)
        self.assertNotIn('Execution succeeded', targets)
        self.assertIn('printf fixed', targets)
        self.assertIn(SUBMIT, targets)

    def test_role_mask_matches_standard_all_assistant_loss(self):
        from unittest.mock import patch
        from tinker_cookbook.renderers import TrainOnWhat
        from tinker_cookbook.supervised.common import datum_from_model_input_weights
        from training.sft import DrawingEncoder

        encoder = DrawingEncoder(self.renderer)
        example = self.example()
        actual = encoder(example)[0]
        messages, _ = encoder.messages(example)
        # Qwen's generic extension-property warning applies to ALL_ASSISTANT;
        # the native-format and per-turn prefix checks above cover these
        # thinking tool trajectories explicitly.
        with patch("tinker_cookbook.renderers.base.logger.warning"):
            inputs, weights = self.renderer.build_supervised_example(
                messages, train_on_what=TrainOnWhat.ALL_ASSISTANT_MESSAGES)
        expected = datum_from_model_input_weights(inputs, weights)
        self.assertEqual(actual.model_input.to_ints(), expected.model_input.to_ints())
        for field in ("target_tokens", "weights"):
            self.assertEqual(actual.loss_fn_inputs[field].data, expected.loss_fn_inputs[field].data)

    def test_rejects_invalid_targets_and_images_outside_tool_observations(self):
        from training.sft import DrawingEncoder
        encoder = DrawingEncoder(self.renderer)
        for indices in ([], [3, 3], [1], [True], [-1], [99]):
            with self.subTest(indices=indices), self.assertRaisesRegex(ValueError, "invalid trainable"):
                encoder({**self.example(), "trainable_message_indices": indices})
        for index in (0, 1, 6):
            example = self.example()
            example["messages"][index]["content"].append({"type": "image", "image": "/unused/preview.png"})
            with self.subTest(index=index), self.assertRaisesRegex(ValueError, "tool preview images"):
                encoder(example)

    def test_masked_write_and_reasoning_have_zero_loss_but_remain_in_context(self):
        from training.sft import DrawingEncoder
        example = self.example()
        example['trainable_message_indices'] = [4, 6]
        example['messages'][2]['content'] = [{'type': 'thinking', 'thinking': 'An unsuccessful draft.'}]
        encoder = DrawingEncoder(self.renderer)
        datum = encoder(example)[0]
        targets = self.targets(datum)
        context = self.tokenizer.decode(datum.model_input.to_ints())
        for text in ('broken()', 'An unsuccessful draft.', 'NameError'):
            self.assertIn(text, context)
            self.assertNotIn(text, targets)
        self.assertIn('printf fixed', targets)
        self.assertIn(SUBMIT, targets)
        # The masked version encodes exactly the same conversation as baseline.
        baseline = encoder({**example, 'trainable_message_indices': [2, 4, 6]})[0]
        self.assertEqual(datum.model_input.to_ints(), baseline.model_input.to_ints())
        masked_weights = datum.loss_fn_inputs['weights'].data
        full_weights = baseline.loss_fn_inputs['weights'].data
        self.assertTrue(all(masked <= full for masked, full in zip(masked_weights, full_weights)))
        self.assertLess(sum(masked_weights), sum(full_weights))

    def test_preview_images_reach_model_and_have_zero_loss(self):
        import tinker
        from training.data import TOOLS, action, message
        from training.sft import DrawingEncoder

        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "preview.png"
            Image.new("RGB", (1920, 1200), "teal").save(path)
            part = {"type": "image", "image": str(path), "imageHash": digest(path.read_bytes())}
            bad_preview = message("tool", "Execution succeeded", tool_call_id="bad")
            bad_preview["content"].append(dict(part))
            good_preview = message("tool", "Execution succeeded", tool_call_id="fixed")
            good_preview["content"].append(dict(part))
            example = {"id": "visual-repair", "tools": TOOLS, "trainable_message_indices": [2, 4, 6],
                       "messages": [message("system", "Draw with pycairo."), message("user", "Draw a ring."),
                                    action("wrong radius", "bad"), bad_preview, action("correct radius", "fixed"),
                                    good_preview, action(SUBMIT, "submit")]}
            original = copy.deepcopy(example)
            encoder = DrawingEncoder(self.vision_renderer, image_processor=self.image_processor)
            data = encoder(example)
            self.assertEqual(example, original)
            self.assertEqual(len(data), 1)
            self.assertIn("correct radius", self.targets(data[0]))
            self.assertIn("wrong radius", self.targets(data[0]))
            self.assertIn(SUBMIT, self.targets(data[0]))
            messages, selected = encoder.messages(example)

            def content_signature(model_input):
                signature = []
                for chunk in model_input.chunks:
                    if isinstance(chunk, tinker.types.ImageChunk):
                        signature.append(("image", digest(chunk.data), chunk.length))
                    else:
                        signature.extend(chunk.tokens)
                return signature

            # The correction sees only its preceding preview; later pixels are
            # present after it in the full causal sequence, before submission.
            full = content_signature(data[0].model_input)
            masked = encoder({**example, "trainable_message_indices": [4, 6]})[0]
            self.assertEqual(content_signature(masked.model_input), full)
            self.assertNotIn("wrong radius", self.targets(masked))
            self.assertIn("correct radius", self.targets(masked))
            self.assertIn(SUBMIT, self.targets(masked))
            for index, expected_images in zip(selected, (0, 1, 2)):
                prompt = self.vision_renderer.build_generation_prompt(messages[:index])
                prefix = content_signature(prompt)
                self.assertEqual(full[:len(prefix) - 1], prefix[:-1])
                self.assertTrue(self.tokenizer.decode([full[len(prefix) - 1]]).startswith(
                    self.tokenizer.decode([prefix[-1]])))
                self.assertEqual(sum(isinstance(c, tinker.types.ImageChunk) for c in prompt.chunks), expected_images)
            for datum in [*data, masked]:
                chunks = datum.model_input.chunks
                self.assertEqual(sum(isinstance(c, tinker.types.ImageChunk) for c in chunks), 2)
                weights = datum.loss_fn_inputs["weights"].data
                self.assertEqual(len(weights), datum.model_input.length)
                self.assertEqual(len(datum.loss_fn_inputs["target_tokens"].data), len(weights))
                offset = 0
                for chunk in chunks:
                    if isinstance(chunk, tinker.types.ImageChunk):
                        self.assertTrue(all(w == 0 for w in weights[max(0, offset - 1):offset + chunk.length - 1]))
                        self.assertLessEqual(chunk.length, 1024 * 1024 // (32 * 32))
                    offset += chunk.length
            with self.assertRaisesRegex(ValueError, "never truncated"):
                DrawingEncoder(self.vision_renderer, max_length=5, image_processor=self.image_processor)(example)
            path.write_bytes(b"tampered preview")
            with self.assertRaisesRegex(ValueError, "image hash mismatch"):
                encoder(example)

@unittest.skipUnless(importlib.util.find_spec("tinker"), "Requires training/requirements.txt")
class TinkerAPITests(unittest.TestCase):
    def mock_service(self, client, model):
        from types import SimpleNamespace
        from unittest.mock import MagicMock
        import tinker

        capabilities = SimpleNamespace(supported_models=[SimpleNamespace(model_name=model)])
        service = MagicMock()
        service.get_server_capabilities.return_value = capabilities
        if hasattr(getattr(tinker, "RestClient", None), "get_server_capabilities"):
            service.get_server_capabilities.side_effect = AssertionError("Use RestClient for capabilities")
            rest_client_patch = patch.object(tinker, "RestClient", autospec=True)
            self.addCleanup(rest_client_patch.stop)
            rest_client = rest_client_patch.start().return_value
            rest_client.get_server_capabilities.return_value.result.return_value = capabilities
            client_future = MagicMock(spec=tinker.APIFuture)
            client_future.result.return_value = client
            client = client_future
        service.create_lora_training_client.return_value = client
        service.create_training_client_from_state_with_optimizer.return_value = client
        return service

    def test_training_api_normalization_checkpoints_and_exact_resume_order(self):
        import contextlib
        import io
        from types import SimpleNamespace
        from unittest.mock import MagicMock, patch
        import tinker
        from training.sft import MODEL_ID, parser, train

        data = [tinker.Datum(model_input=tinker.ModelInput.from_ints([10, token]),
                             loss_fn_inputs={"target_tokens": tinker.TensorData(data=[token, 12], dtype="int64", shape=[2]),
                                             "weights": tinker.TensorData(data=[0.0, 1.0], dtype="float32", shape=[2])})
                for token in (11, 21)]
        manifest = {"dataset_sha256": "dataset", "api_doc_sha256": "docs",
                    "conversion": CONVERSION, "input_mode": INPUT_MODE, "loss_policy": LOSS_POLICY}
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            args = parser().parse_args(["--dataset", "accepted.jsonl", "--output-dir", temp,
                                       "--batch-size", "1", "--max-steps", "1", "--lr-schedule", "constant"])
            client = MagicMock()
            client.forward_backward.return_value.result.return_value = SimpleNamespace(metrics={"loss:sum": 1.25})
            client.save_state.return_value.result.return_value = SimpleNamespace(path="tinker://run/weights/state")
            client.save_weights_for_sampler.return_value.result.return_value = SimpleNamespace(path="tinker://run/sampler_weights/final")
            service = self.mock_service(client, MODEL_ID)
            with patch("tinker.ServiceClient", return_value=service), contextlib.redirect_stdout(io.StringIO()):
                train(args, data, dict(manifest))
                service.create_lora_training_client.assert_called_once_with(base_model=MODEL_ID, rank=32, seed=42)
                self.assertEqual(client.optim_step.call_count, 1)
                forwarded, loss = client.forward_backward.call_args.args
                self.assertEqual(loss, "cross_entropy")
                self.assertAlmostEqual(sum(sum(d.loss_fn_inputs["weights"].data) for d in forwarded), 1)
                first_input = forwarded[0].model_input
                checkpoint = output / "checkpoint-000001.json"
                self.assertTrue(checkpoint.is_file())
                self.assertEqual(json.loads((output / "final.json").read_text())["sampler_path"],
                                 "tinker://run/sampler_weights/final")
                args.resume_from_checkpoint = checkpoint
                args.max_steps = 2
                legacy = json.loads(checkpoint.read_text())
                legacy_path = output / "legacy-checkpoint.json"
                for conversion in ("bash-trajectory-preview-images-selective-loss-v6",
                                   "bash-trajectory-preview-images-assistant-only-v7",
                                   "bash-trajectory-separate-write-preview-assistant-only-v8"):
                    legacy["config"]["conversion"] = conversion
                    legacy_path.write_text(json.dumps(legacy))
                    args.resume_from_checkpoint = legacy_path
                    with self.subTest(conversion=conversion), self.assertRaisesRegex(ValueError, "configuration does not match"):
                        train(args, data, dict(manifest))
                service.create_training_client_from_state_with_optimizer.assert_not_called()
                args.resume_from_checkpoint = checkpoint
                with self.assertRaisesRegex(ValueError, "configuration does not match"):
                    train(args, data, {**manifest, "loss_policy": "assistant-only"})
                service.create_training_client_from_state_with_optimizer.assert_not_called()
                (output / "final.json").unlink()  # Simulate interruption before final export.
                metrics_path = output / "metrics.jsonl"
                committed_metrics = metrics_path.read_bytes()
                metrics_path.write_bytes(committed_metrics + b'{"step": 2, "uncommitted": true}\n'
                                         b'{"step": 3, "detail": "\xe2\x82')
                train(args, data, dict(manifest))
                service.create_training_client_from_state_with_optimizer.assert_called_once_with("tinker://run/weights/state")
                self.assertEqual(client.optim_step.call_count, 2)
                second_input = client.forward_backward.call_args.args[0][0].model_input
                self.assertNotEqual(first_input, second_input)
                self.assertEqual(json.loads((output / "checkpoint-000002.json").read_text())["step"], 2)
                self.assertTrue(metrics_path.read_bytes().startswith(committed_metrics))
                self.assertEqual([row["step"] for row in map(json.loads, metrics_path.read_text().splitlines())],
                                 [1, 2])
                self.assertNotIn("uncommitted", metrics_path.read_text())
                args.learning_rate *= 2
                with self.assertRaisesRegex(ValueError, "configuration does not match"):
                    train(args, data, dict(manifest))
                self.assertEqual(client.optim_step.call_count, 2)

    def test_retry_before_first_checkpoint_replays_from_step_zero(self):
        import contextlib
        import io
        from types import SimpleNamespace
        from unittest.mock import MagicMock
        import tinker
        from training.sft import MODEL_ID, parser, train

        datum = tinker.Datum(model_input=tinker.ModelInput.from_ints([1, 2]),
            loss_fn_inputs={"target_tokens": tinker.TensorData(data=[1, 2], dtype="int64", shape=[2]),
                            "weights": tinker.TensorData(data=[0., 1.], dtype="float32", shape=[2])})
        manifest = {"dataset_sha256": "dataset", "api_doc_sha256": "docs",
                    "conversion": CONVERSION, "input_mode": INPUT_MODE, "loss_policy": LOSS_POLICY}
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            args = parser().parse_args(["--dataset", "accepted.jsonl", "--output-dir", temp])
            client = MagicMock()
            client.forward_backward.return_value.result.return_value = SimpleNamespace(metrics={"loss": 1.0})
            state = client.save_state.return_value.result
            state.side_effect = RuntimeError("interrupted")
            client.save_weights_for_sampler.return_value.result.return_value = SimpleNamespace(path="tinker://sampler")
            service = self.mock_service(client, MODEL_ID)
            with patch("tinker.ServiceClient", return_value=service), contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(RuntimeError, "interrupted"):
                    train(args, [datum], dict(manifest))
                metrics = output / "metrics.jsonl"
                self.assertEqual({path.name for path in output.iterdir()},
                                 {".run.lock", "training-manifest.json", "metrics.jsonl"})
                with metrics.open("ab") as stream:
                    stream.write(b'{"step":')
                state.side_effect = None
                state.return_value = SimpleNamespace(path="tinker://state")
                train(args, [datum], dict(manifest))
                self.assertEqual(service.create_lora_training_client.call_count, 2)
                service.create_training_client_from_state_with_optimizer.assert_not_called()
                self.assertEqual([json.loads(line)["step"] for line in metrics.read_text().splitlines()], [1])

    def test_legacy_resume_survives_manifest_upgrade_and_finalizes_at_last_step(self):
        import contextlib
        import io
        from types import SimpleNamespace
        from unittest.mock import MagicMock, patch
        import tinker
        from training.sft import MODEL_ID, parser, train

        datum = tinker.Datum(model_input=tinker.ModelInput.from_ints([1, 2]),
            loss_fn_inputs={"target_tokens": tinker.TensorData(data=[1, 2], dtype="int64", shape=[2]),
                            "weights": tinker.TensorData(data=[0., 1.], dtype="float32", shape=[2])})
        manifest = {"dataset_sha256": "dataset", "api_doc_sha256": "docs",
                    "conversion": CONVERSION, "input_mode": INPUT_MODE, "loss_policy": LOSS_POLICY}
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            args = parser().parse_args(["--dataset", "accepted.jsonl", "--output-dir", temp,
                                        "--batch-size", "1", "--lr-schedule", "constant"])
            client = MagicMock()
            client.forward_backward.return_value.result.return_value = SimpleNamespace(metrics={})
            client.save_state.return_value.result.return_value = SimpleNamespace(path="tinker://state")
            client.save_weights_for_sampler.return_value.result.return_value = SimpleNamespace(path="tinker://sampler")
            service = self.mock_service(client, MODEL_ID)
            with patch("tinker.ServiceClient", return_value=service), contextlib.redirect_stdout(io.StringIO()):
                train(args, [datum], dict(manifest))
                checkpoint = output / "checkpoint-000001.json"
                recorded = output / "training-manifest.json"
                for path in (checkpoint, recorded):
                    value = json.loads(path.read_text())
                    del value["config"]["processor_revision"]
                    path.write_text(json.dumps(value))
                (output / "final.json").unlink()
                args.resume_from_checkpoint = checkpoint
                # Simulate an interruption after the manifest has been upgraded.
                client.save_weights_for_sampler.side_effect = RuntimeError("interrupted")
                with self.assertRaisesRegex(RuntimeError, "interrupted"):
                    train(args, [datum], dict(manifest))
                client.save_weights_for_sampler.side_effect = None
                train(args, [datum], dict(manifest))
                final = json.loads((output / "final.json").read_text())
                self.assertEqual(final["config"], json.loads(recorded.read_text())["config"])
                self.assertIn("processor_revision", final["config"])
                self.assertEqual(client.optim_step.call_count, 1)

    def test_cosine_decay_resumes_at_same_rate_and_pins_schedule_horizon(self):
        import contextlib
        import io
        import math
        from types import SimpleNamespace
        from unittest.mock import MagicMock, patch
        import tinker
        from training.sft import MODEL_ID, parser, train

        datum = tinker.Datum(model_input=tinker.ModelInput.from_ints([10, 11]),
                            loss_fn_inputs={"target_tokens": tinker.TensorData(data=[11, 12], dtype="int64", shape=[2]),
                                            "weights": tinker.TensorData(data=[0.0, 1.0], dtype="float32", shape=[2])})
        manifest = {"dataset_sha256": "dataset", "api_doc_sha256": "docs",
                    "conversion": CONVERSION, "input_mode": INPUT_MODE, "loss_policy": LOSS_POLICY}
        with tempfile.TemporaryDirectory() as temp:
            args = parser().parse_args(["--dataset", "accepted.jsonl", "--output-dir", temp,
                                       "--batch-size", "1", "--lr-schedule", "cosine", "--save-every", "1"])
            client = MagicMock()
            result = MagicMock()
            result.result.return_value = SimpleNamespace(metrics={"loss:sum": 1.25})
            client.forward_backward.side_effect = [result, result, RuntimeError("interrupted")]
            client.save_state.return_value.result.return_value = SimpleNamespace(path="tinker://run/weights/state")
            client.save_weights_for_sampler.return_value.result.return_value = SimpleNamespace(path="tinker://run/sampler_weights/final")
            service = self.mock_service(client, MODEL_ID)
            with patch("tinker.ServiceClient", return_value=service), contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(RuntimeError, "interrupted"):
                    train(args, [datum] * 4, dict(manifest))
                args.resume_from_checkpoint = Path(temp) / "checkpoint-000002.json"
                client.forward_backward.side_effect = None
                client.forward_backward.return_value = result
                train(args, [datum] * 4, dict(manifest))
                rates = [call.args[0].learning_rate for call in client.optim_step.call_args_list]
                expected = [args.learning_rate * 0.5 * (1 + math.cos(math.pi * i / 4)) for i in range(4)]
                self.assertEqual(len(rates), 4)
                for actual, target in zip(rates, expected):
                    self.assertAlmostEqual(actual, target)
                rows = [json.loads(line) for line in (Path(temp) / "metrics.jsonl").read_text().splitlines()]
                self.assertEqual([r["step"] for r in rows], [1, 2, 3, 4])
                self.assertEqual([r["learning_rate"] for r in rows], rates)
                self.assertTrue(all(r["batch_size"] == 1 for r in rows))
                args.epochs = 2
                with self.assertRaisesRegex(ValueError, "configuration does not match"):
                    train(args, [datum] * 4, dict(manifest))


class TrainingCLITests(unittest.TestCase):
    def test_defaults_use_cosine_and_non_thinking_renderers(self):
        from training.sft import parser, renderer_for_model
        self.assertEqual(parser().parse_args(['--dataset', 'accepted.jsonl']).lr_schedule, 'cosine')
        self.assertEqual(parser().parse_args(['--dataset', 'accepted.jsonl']).loss_policy, LOSS_POLICY)
        for model, renderer in [('Qwen/Qwen3.5-4B', 'qwen3_5_disable_thinking'),
                                ('Qwen/Qwen3.6-35B-A3B', 'qwen3_5_disable_thinking'),
                                ('Qwen/Qwen3.8-27B', 'qwen3_8_disable_thinking')]:
            self.assertEqual(renderer_for_model(model + ':peft:262144'), renderer)

    def test_qwen36_35b_a3b_can_start_sft_without_model_validation_error(self):
        import contextlib
        import io
        from types import SimpleNamespace
        from training.sft import main

        datum = SimpleNamespace(model_input=SimpleNamespace(length=10),
                                loss_fn_inputs={"weights": SimpleNamespace(data=[0, 1])})
        with tempfile.TemporaryDirectory() as temp, \
             patch("training.sft.load_examples", return_value=([{"id": "sample"}],
                   {"unreviewed_records": 0})), \
             patch("training.sft.create_encoder", return_value=lambda example: [datum]) as encoder, \
             patch("training.sft.train") as train, \
             contextlib.redirect_stdout(io.StringIO()):
            variant = "Qwen/Qwen3.6-35B-A3B:peft:262144"
            main(["--dataset", "accepted.jsonl", "--output-dir", str(Path(temp) / "sft"),
                  "--model", variant])
            encoder.assert_called_once()
            self.assertEqual(encoder.call_args.args[0], "Qwen/Qwen3.6-35B-A3B")
            train.assert_called_once()
            self.assertEqual(train.call_args.args[0].model, variant)
            self.assertEqual(train.call_args.args[0].max_length, 262144)
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main(["--dataset", "accepted.jsonl", "--output-dir", str(Path(temp) / "other"),
                      "--model", "Qwen/Qwen3.5-35B-A3B-Base"])
            self.assertEqual(train.call_count, 1)

    def test_preflight_does_not_create_a_service_client(self):
        import contextlib
        import io
        from types import SimpleNamespace
        from unittest.mock import patch
        from training.sft import main
        from training.data import message

        example = {"id": "sample", "messages": [message("system", "Instructions")], "tools": [],
                   "trainable_message_indices": []}
        manifest = {"unreviewed_records": 1}
        datum = SimpleNamespace(model_input=SimpleNamespace(length=10),
                                loss_fn_inputs={"weights": SimpleNamespace(data=[0, 1])})
        with patch("training.sft.load_examples", return_value=([example], manifest)), \
             patch("training.sft.create_encoder", return_value=lambda e: [datum]) as encoder, \
             patch("training.sft.train") as train, contextlib.redirect_stdout(io.StringIO()):
            main(["--dataset", "accepted.jsonl", "--dry-run"])
            encoder.assert_not_called()
            train.assert_not_called()
            main(["--dataset", "accepted.jsonl", "--check-batch"])
            encoder.assert_called_once()
            train.assert_not_called()
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                main(["--dataset", "accepted.jsonl"])
            train.assert_not_called()

    def test_batch_order_is_deterministic_across_epochs(self):
        from training.sft import batches
        first = list(batches(list(range(10)), 3, 2, 42))
        self.assertEqual(first, list(batches(list(range(10)), 3, 2, 42)))
        for epoch in (first[:4], first[4:]):
            self.assertEqual(sorted(item for batch in epoch for item in batch), list(range(10)))
        self.assertNotEqual(first[:4], first[4:])

    def test_release_batch_plan_counts_trajectories_once(self):
        from training.sft import batches

        plan = list(batches(list(range(903)), 32, 1, 42))
        self.assertEqual(len(plan), 29)
        self.assertEqual([len(b) for b in plan], [32] * 28 + [7])
        self.assertEqual(sorted(item for batch in plan for item in batch), list(range(903)))


if __name__ == "__main__":
    unittest.main()

class MetadataProfileTests(unittest.TestCase):
    def test_encoder_loads_pinned_metadata_for_hosted_suffix(self):
        from drawing.model_profiles import QWEN36_MODEL_ID, resolve_model
        from training.sft import create_encoder
        profile = resolve_model(QWEN36_MODEL_ID)
        with patch('transformers.AutoTokenizer.from_pretrained') as tokenizer, \
             patch('transformers.AutoImageProcessor.from_pretrained') as processor, \
             patch('tinker_cookbook.renderers.get_renderer') as renderer:
            create_encoder(QWEN36_MODEL_ID + ':peft:262144', 100)
            tokenizer.assert_called_once_with(QWEN36_MODEL_ID, revision=profile['revision'])
            processor.assert_called_once_with(QWEN36_MODEL_ID, revision=profile['revision'])
            renderer.assert_called_once_with(profile['renderer'], tokenizer.return_value,
                                             image_processor=processor.return_value)
