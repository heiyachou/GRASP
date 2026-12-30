import csv

import torch
from torch.optim import Adam
from sklearn.metrics import average_precision_score, roc_auc_score

from .data import Data
from .losses import graph_hypergraph_neighbor_contrast, link_bce_loss
from .models.momentum import copy_student_to_teacher, freeze_teacher, momentum_update_teacher


class Trainer:


    def __init__(self, args, data: Data, student, teacher, hyper_view, predictor):
        self.args = args
        self.data = data
        self.student = student
        self.teacher = teacher
        self.hyper_view = hyper_view
        self.predictor = predictor
        self.device = torch.device(args.device)

        self.student.to(self.device)
        self.teacher.to(self.device)
        self.predictor.to(self.device)
        self.hyper_view.to(self.device)

        freeze_teacher(self.teacher)
        self.pretrain_optimizer = Adam(
            list(self.student.parameters()) + list(self.predictor.parameters()),
            lr=args.lr,
        )
        train_parameters = list(self.student.parameters()) + list(self.predictor.parameters())
        train_parameters += list(self.hyper_view.parameters())
        self.optimizer = Adam(train_parameters, lr=args.lr)

    @staticmethod
    def _module_state_cpu(module):
        return {
            key: value.detach().cpu().clone()
            for key, value in module.state_dict().items()
        }

    def _capture_model_state(self):
        state = {
            "student": self._module_state_cpu(self.student),
            "teacher": self._module_state_cpu(self.teacher),
            "predictor": self._module_state_cpu(self.predictor),
        }
        state["hyper_view"] = self._module_state_cpu(self.hyper_view)
        return state

    def _load_model_state(self, state):
        self.student.load_state_dict(state["student"])
        self.teacher.load_state_dict(state["teacher"])
        self.predictor.load_state_dict(state["predictor"])
        self.hyper_view.load_state_dict(state["hyper_view"])

    def pretrain(self):


        for epoch in range(1, self.args.pre_epochs + 1):
            self.student.train()
            self.predictor.train()
            running_loss = 0.0

            self.data.refresh_augmented_adjacency()
            for pairs, labels in self.data.train_loader():
                self.pretrain_optimizer.zero_grad()
                embeddings = self.student(self.data.features, self.data.aug_adj)
                predictions = self.predictor(embeddings, pairs)
                loss = link_bce_loss(predictions, labels)
                loss.backward()
                self.pretrain_optimizer.step()
                running_loss += loss.item()

            print(f"Pretrain Epoch:{epoch} loss:{running_loss:.5f}")

        copy_student_to_teacher(self.student, self.teacher)
        freeze_teacher(self.teacher)

    def _hypergraph_embeddings(self):
        with torch.no_grad():
            teacher_embeddings = self.teacher(self.data.features, self.data.adj)
        return self.hyper_view(teacher_embeddings)[0]

    def train_epoch(self):


        self.student.train()
        self.predictor.train()
        self.teacher.eval()
        self.hyper_view.train()

        self.data.refresh_augmented_adjacency()

        total_loss = 0.0
        total_link_loss = 0.0
        total_contrast_loss = 0.0
        batch_count = 0

        for pairs, labels in self.data.train_loader():
            self.optimizer.zero_grad()

            student_embeddings = self.student(self.data.features, self.data.aug_adj)
            predictions = self.predictor(student_embeddings, pairs)
            link_loss = link_bce_loss(predictions, labels)

            contrast_loss = graph_hypergraph_neighbor_contrast(
                student_embeddings,
                self._hypergraph_embeddings(),
                self.data.neighbor_mask,
                tau=self.args.contrast_tau,
            )

            loss = link_loss + self.args.contrast_beta * contrast_loss
            loss.backward()
            self.optimizer.step()
            momentum_update_teacher(self.student, self.teacher, self.args.teacher_momentum)

            total_loss += loss.item()
            total_link_loss += link_loss.item()
            total_contrast_loss += contrast_loss.item()
            batch_count += 1

        return {
            "loss": total_loss / batch_count,
            "link_loss": total_link_loss / batch_count,
            "contrast_loss": total_contrast_loss / batch_count,
        }

    def evaluate(self, split):


        if split == "val":
            pairs, labels = self.data.val_data()
        elif split == "test":
            pairs, labels = self.data.test_data()
        else:
            raise ValueError("split must be 'val' or 'test'")

        self.student.eval()
        self.predictor.eval()
        with torch.no_grad():
            embeddings = self.student(self.data.features, self.data.adj)
            predictions = self.predictor(embeddings, pairs)
            scores = torch.sigmoid(predictions).view(-1)

        y_score = scores.detach().cpu().numpy().flatten()
        y_true = labels.detach().cpu().numpy().flatten().astype(int)

        auc = roc_auc_score(y_true=y_true, y_score=y_score)
        aupr = average_precision_score(y_true=y_true, y_score=y_score)
        aupr_norm = aupr / y_true.mean()
        return float(auc), float(aupr), float(aupr_norm)

    def fit(self):


        evaluation_mode = getattr(self.args, "evaluation_mode", "legacy_test")
        allowed_modes = {"legacy_test", "val_only", "final_test", "frozen_epoch_test"}
        if evaluation_mode not in allowed_modes:
            raise ValueError(
                "evaluation_mode must be 'legacy_test', 'val_only', 'final_test', "
                "or 'frozen_epoch_test'"
            )
        frozen_epoch = getattr(self.args, "frozen_epoch", None)
        if evaluation_mode == "frozen_epoch_test":
            if frozen_epoch is None or not 1 <= int(frozen_epoch) <= self.args.epochs:
                raise ValueError("frozen_epoch_test requires frozen_epoch in [1, epochs]")
            frozen_epoch = int(frozen_epoch)
        elif frozen_epoch is not None:
            raise ValueError("frozen_epoch is only valid with frozen_epoch_test")

        self.pretrain()

        run_name = f"GRASP_{self.args.cell_type}_{self.args.net_type}_{self.args.net_scale}_{self.args.sample}"
        save_model = getattr(self.args, "save_model", True)
        if save_model:
            self.args.model_path.mkdir(parents=True, exist_ok=True)
        self.args.result_path.mkdir(parents=True, exist_ok=True)
        model_file = self.args.model_path / f"{run_name}.pt"
        history_file = self.args.result_path / f"{run_name}_history.csv"
        best_file = self.args.result_path / f"{run_name}_best.csv"

        best_val_score = -1.0
        best_val_index = None
        best_val_state = None
        best_val_row = None
        frozen_index = None
        frozen_state = None
        frozen_row = None
        history = []

        for epoch in range(1, self.args.epochs + 1):
            train_log = self.train_epoch()
            val_auc, val_aupr, val_aupr_norm = self.evaluate("val")
            test_auc = test_aupr = test_aupr_norm = ""
            row = {
                "epoch": epoch,
                "loss": train_log["loss"],
                "link_loss": train_log["link_loss"],
                "contrast_loss": train_log["contrast_loss"],
                "val_auc": val_auc,
                "val_aupr": val_aupr,
                "val_aupr_norm": val_aupr_norm,
                "is_best": 0,
                "is_val_best": 0,
                "is_final": 0,
            }
            if evaluation_mode != "val_only":
                row.update(
                    {
                        "test_auc": test_auc,
                        "test_aupr": test_aupr,
                        "test_aupr_norm": test_aupr_norm,
                    }
                )

            history.append(row)

            if evaluation_mode == "frozen_epoch_test" and epoch == frozen_epoch:
                frozen_index = len(history) - 1
                frozen_row = row.copy()
                frozen_state = self._capture_model_state()

            val_best_score = float(row["val_aupr"])
            if val_best_score > best_val_score:
                best_val_score = val_best_score
                best_val_index = len(history) - 1
                best_val_row = row.copy()
                best_val_state = self._capture_model_state()

            print(
                f"Epoch:{epoch} "
                f"loss:{train_log['loss']:.5f} "
                f"link:{train_log['link_loss']:.5f} "
                f"contrast:{train_log['contrast_loss']:.5f} "
                f"val_auc:{val_auc:.5f} "
                f"val_aupr:{val_aupr:.5f} "
                f"val_aupr_norm:{val_aupr_norm:.5f}"
            )

        if not history:
            raise RuntimeError("No epoch was completed; check epochs and training configuration.")

        if best_val_index is None or best_val_state is None or best_val_row is None:
            raise RuntimeError("No validation-best checkpoint was captured.")
        if evaluation_mode == "frozen_epoch_test" and (
            frozen_index is None or frozen_state is None or frozen_row is None
        ):
            raise RuntimeError("The requested frozen checkpoint was not captured.")

        final_row = history[-1]
        final_row["is_final"] = 1
        history[best_val_index]["is_val_best"] = 1
        if evaluation_mode == "frozen_epoch_test":
            history[frozen_index]["is_best"] = 1
        else:
            history[best_val_index]["is_best"] = 1

        last_state = self._capture_model_state()
        if evaluation_mode == "val_only":
            selected_row = best_val_row
            selected_metric = "val_aupr"
            selected_score = best_val_score
            checkpoint_rule = "val_best"
        elif evaluation_mode == "frozen_epoch_test":
            last_test_auc = last_test_aupr = last_test_aupr_norm = ""
            val_best_test_auc = val_best_test_aupr = val_best_test_aupr_norm = ""
            self._load_model_state(frozen_state)
            selected_test_auc, selected_test_aupr, selected_test_aupr_norm = self.evaluate("test")
            self._load_model_state(last_state)
            selected_row = frozen_row
            selected_metric = "frozen_epoch"
            selected_score = float(frozen_epoch)
            checkpoint_rule = "within_sample_seed_shared_rolling10_valbest"
        else:
            last_test_auc, last_test_aupr, last_test_aupr_norm = self.evaluate("test")
            self._load_model_state(best_val_state)
            val_best_test_auc, val_best_test_aupr, val_best_test_aupr_norm = self.evaluate("test")
            self._load_model_state(last_state)
            selected_row = best_val_row
            selected_metric = "val_aupr"
            selected_score = best_val_score
            checkpoint_rule = "val_best"
            selected_test_auc = val_best_test_auc
            selected_test_aupr = val_best_test_aupr
            selected_test_aupr_norm = val_best_test_aupr_norm

        final_result = {
            "epoch": selected_row["epoch"],
            "evaluation_mode": evaluation_mode,
            "select_metric": selected_metric,
            "select_score": selected_score,
            "checkpoint_rule": checkpoint_rule,
            "val_best_select_metric": "val_aupr",
            "stopped_early": 0,
            "val_auc": selected_row["val_auc"],
            "val_aupr": selected_row["val_aupr"],
            "val_aupr_norm": selected_row["val_aupr_norm"],
            "last_epoch": final_row["epoch"],
            "last_checkpoint_rule": "last_epoch",
            "last_select_metric": "last",
            "last_select_score": float(final_row["epoch"]),
            "last_val_auc": final_row["val_auc"],
            "last_val_aupr": final_row["val_aupr"],
            "last_val_aupr_norm": final_row["val_aupr_norm"],
        }
        if evaluation_mode != "val_only":
            final_result.update(
                {
                    "test_auc": selected_test_auc,
                    "test_aupr": selected_test_aupr,
                    "test_aupr_norm": selected_test_aupr_norm,
                    "last_test_auc": last_test_auc,
                    "last_test_aupr": last_test_aupr,
                    "last_test_aupr_norm": last_test_aupr_norm,
                }
            )

        final_result.update(
            {
                "val_best_epoch": best_val_row["epoch"],
                "val_best_checkpoint_rule": "val_best",
                "val_best_select_metric": "val_aupr",
                "val_best_select_score": best_val_score,
                "val_best_val_auc": best_val_row["val_auc"],
                "val_best_val_aupr": best_val_row["val_aupr"],
                "val_best_val_aupr_norm": best_val_row["val_aupr_norm"],
            }
        )
        if evaluation_mode != "val_only":
            final_result.update(
                {
                    "val_best_test_auc": val_best_test_auc,
                    "val_best_test_aupr": val_best_test_aupr,
                    "val_best_test_aupr_norm": val_best_test_aupr_norm,
                }
            )
        if evaluation_mode == "frozen_epoch_test":
            final_result["frozen_epoch"] = frozen_epoch
            history[frozen_index]["test_auc"] = selected_test_auc
            history[frozen_index]["test_aupr"] = selected_test_aupr
            history[frozen_index]["test_aupr_norm"] = selected_test_aupr_norm
        elif evaluation_mode != "val_only":
            final_row["test_auc"] = last_test_auc
            final_row["test_aupr"] = last_test_aupr
            final_row["test_aupr_norm"] = last_test_aupr_norm

        if save_model:
            checkpoint = {
                "student": last_state["student"],
                "teacher": last_state["teacher"],
                "predictor": last_state["predictor"],
                "last_state": last_state,
                "val_best_state": best_val_state,
                "best_result": final_result,
            }
            if evaluation_mode == "frozen_epoch_test":
                checkpoint["frozen_state"] = frozen_state
            checkpoint["hyper_view"] = last_state["hyper_view"]
            torch.save(checkpoint, model_file)

        if history:
            with history_file.open("w", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=list(history[0].keys()))
                writer.writeheader()
                writer.writerows(history)

        with best_file.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(final_result.keys()))
            writer.writeheader()
            writer.writerow(final_result)

        if evaluation_mode == "val_only":
            print(
                f"Final Epoch:{final_result['epoch']} "
                f"mode:{evaluation_mode} "
                f"rule:{final_result['checkpoint_rule']} "
                f"val_auc:{final_result['val_auc']:.5f} "
                f"val_aupr:{final_result['val_aupr']:.5f} "
                f"validation_only:1"
            )
            print(
                f"ValBest Epoch:{final_result['val_best_epoch']} "
                f"mode:{evaluation_mode} "
                f"metric:{final_result['val_best_select_metric']} "
                f"score:{final_result['val_best_select_score']:.5f} "
                f"validation_only:1"
            )
        elif evaluation_mode == "frozen_epoch_test":
            print(
                f"Final Epoch:{final_result['epoch']} "
                f"mode:{evaluation_mode} "
                f"rule:{final_result['checkpoint_rule']} "
                f"val_auc:{final_result['val_auc']:.5f} "
                f"test_auc:{final_result['test_auc']:.5f} "
                f"test_aupr:{final_result['test_aupr']:.5f} "
                f"test_aupr_norm:{final_result['test_aupr_norm']:.5f}"
            )
            print(
                f"ValBest Epoch:{final_result['val_best_epoch']} "
                f"mode:{evaluation_mode} "
                f"metric:{final_result['val_best_select_metric']} "
                f"score:{final_result['val_best_select_score']:.5f} "
                f"test_skipped:1"
            )
        else:
            print(
                f"Final Epoch:{final_result['epoch']} "
                f"mode:{evaluation_mode} "
                f"rule:{final_result['checkpoint_rule']} "
                f"val_auc:{final_result['val_auc']:.5f} "
                f"test_auc:{final_result['test_auc']:.5f} "
                f"test_aupr:{final_result['test_aupr']:.5f} "
                f"test_aupr_norm:{final_result['test_aupr_norm']:.5f}"
            )
            print(
                f"ValBest Epoch:{final_result['val_best_epoch']} "
                f"mode:{evaluation_mode} "
                f"metric:{final_result['val_best_select_metric']} "
                f"score:{final_result['val_best_select_score']:.5f} "
                f"test_auc:{final_result['val_best_test_auc']:.5f} "
                f"test_aupr:{final_result['val_best_test_aupr']:.5f} "
                f"test_aupr_norm:{final_result['val_best_test_aupr_norm']:.5f}"
            )
        if save_model:
            print(f"Saved model:{model_file}")
        else:
            print("Skipped model save")
        print(f"Saved history:{history_file}")
        print(f"Saved best result:{best_file}")
        return final_result
