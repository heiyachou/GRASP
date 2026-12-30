import numpy as np
import pandas as pd

SPLIT_NAMES = ('train', 'validation', 'test')


def pair_key(source, target):
    return tuple(sorted((int(source), int(target))))


def _group_positive_edges(label_values):
    groups = {}
    for source, target in label_values:
        edge = (int(source), int(target))
        group = groups.setdefault(pair_key(*edge), [])
        if edge not in group:
            group.append(edge)
    return list(groups.values())


def _assign_edge_groups(groups, split_targets):
    if set(split_targets) != set(SPLIT_NAMES):
        raise ValueError('split_targets must contain train, validation, and test')

    if sum(len(group) for group in groups) != sum(split_targets.values()):
        raise ValueError('positive group size does not match split targets')

    single_groups = []
    double_groups = []
    for group in groups:
        if len(group) == 1:
            single_groups.append(group)
        elif len(group) == 2:
            double_groups.append(group)
        else:
            raise ValueError('an unordered positive group must contain one or two edges')

    max_double_groups = sum(split_targets[name] // 2 for name in SPLIT_NAMES)
    if len(double_groups) > max_double_groups:
        raise ValueError('split targets cannot keep reciprocal positives together')

    np.random.shuffle(single_groups)
    np.random.shuffle(double_groups)

    double_counts = {}
    remaining_double_groups = len(double_groups)
    for name in SPLIT_NAMES:
        count = min(split_targets[name] // 2, remaining_double_groups)
        double_counts[name] = count
        remaining_double_groups -= count

    if remaining_double_groups != 0:
        raise ValueError('failed to allocate all reciprocal positive groups')

    result = {name: [] for name in SPLIT_NAMES}
    group_index = 0
    for name in SPLIT_NAMES:
        for group in double_groups[group_index:group_index + double_counts[name]]:
            result[name].extend(group)
        group_index += double_counts[name]

    single_counts = {
        name: split_targets[name] - 2 * double_counts[name]
        for name in SPLIT_NAMES
    }
    if sum(single_counts.values()) != len(single_groups):
        raise ValueError('split targets cannot allocate singleton positive groups')

    group_index = 0
    for name in SPLIT_NAMES:
        for group in single_groups[group_index:group_index + single_counts[name]]:
            result[name].extend(group)
        group_index += single_counts[name]

    return result


def _reserve_negative_edge(split_name, source, target, positive_keys, key_owner, seen_pairs):
    edge = (int(source), int(target))
    key = pair_key(*edge)
    if source == target or key in positive_keys or edge in seen_pairs:
        return None
    if key in key_owner and key_owner[key] != split_name:
        return None
    seen_pairs.add(edge)
    key_owner[key] = split_name
    return edge


def _sample_negative_for_source(split_name, source, gene_set, positive_keys, key_owner, seen_pairs):
    max_attempts = max(100, len(gene_set) * 10)
    for _ in range(max_attempts):
        edge = _reserve_negative_edge(
            split_name,
            source,
            int(np.random.choice(gene_set)),
            positive_keys,
            key_owner,
            seen_pairs,
        )
        if edge is not None:
            return edge
    for target in gene_set:
        edge = _reserve_negative_edge(
            split_name, source, int(target), positive_keys, key_owner, seen_pairs
        )
        if edge is not None:
            return edge
    raise ValueError('unable to sample an isolated negative edge')


def _sample_negative_edges_for_sources(split_name, sources, gene_set, positive_keys, key_owner):
    negatives = []
    seen_pairs = set()
    for source in sources:
        negatives.append(
            _sample_negative_for_source(
                split_name, int(source), gene_set, positive_keys, key_owner, seen_pairs
            )
        )
    return negatives


def _sample_random_negative_edges(split_name, count, tf_set, gene_set, positive_keys, key_owner):
    negatives = []
    seen_pairs = set()
    for _ in range(count):
        source = int(np.random.choice(tf_set))
        candidate_sources = [source] + [
            int(tf) for tf in tf_set if int(tf) != source
        ]
        for candidate_source in candidate_sources:
            try:
                edge = _sample_negative_for_source(
                    split_name,
                    candidate_source,
                    gene_set,
                    positive_keys,
                    key_owner,
                    seen_pairs,
                )
            except ValueError:
                continue
            negatives.append(edge)
            break
        else:
            raise ValueError('unable to sample an isolated random negative edge')
    return negatives


def _write_split(path, positives, negatives):
    pairs = list(positives) + list(negatives)
    labels = [1] * len(positives) + [0] * len(negatives)
    sample = pd.DataFrame(pairs, columns=['TF', 'Target'])
    sample['Label'] = labels
    sample.to_csv(path)


def _generic_positive_targets(pos_dict, p_val):
    targets = {name: 0 for name in SPLIT_NAMES}
    for positives in pos_dict.values():
        count = len(positives)
        if count <= 1:
            if np.random.uniform(0, 1) <= p_val:
                targets['train'] += count
            else:
                targets['test'] += count
        elif count == 2:
            targets['train'] += 1
            targets['test'] += 1
        else:
            initial_train = count * 2 // 3
            validation = initial_train // 5
            targets['train'] += initial_train - validation
            targets['validation'] += validation
            targets['test'] += count - initial_train
    return targets


def train_val_test_set(label_file,Gene_file,TF_file,train_set_file,val_set_file,test_set_file,density,p_val=0.5):

    gene_set = pd.read_csv(Gene_file, index_col=0)['index'].values
    tf_set = pd.read_csv(TF_file, index_col=0)['index'].values
    label_values = pd.read_csv(label_file, index_col=0)[['TF', 'Target']].values

    pos_dict = {}
    for source, target in label_values:
        pos_dict.setdefault(int(source), []).append(int(target))

    positive_splits = _assign_edge_groups(
        _group_positive_edges(label_values), _generic_positive_targets(pos_dict, p_val)
    )
    positive_keys = {pair_key(source, target) for source, target in label_values}
    key_owner = {}

    train_negatives = _sample_negative_edges_for_sources(
        'train',
        [source for source, _ in positive_splits['train']],
        gene_set,
        positive_keys,
        key_owner,
    )
    validation_negatives = _sample_negative_edges_for_sources(
        'validation',
        [source for source, _ in positive_splits['validation']],
        gene_set,
        positive_keys,
        key_owner,
    )
    test_negative_count = int(len(positive_splits['test']) // density - len(positive_splits['test']))
    test_negatives = _sample_random_negative_edges(
        'test',
        test_negative_count,
        tf_set,
        gene_set,
        positive_keys,
        key_owner,
    )

    _write_split(train_set_file, positive_splits['train'], train_negatives)
    _write_split(val_set_file, positive_splits['validation'], validation_negatives)
    _write_split(test_set_file, positive_splits['test'], test_negatives)


def _specific_positive_targets(pos_dict, ratio, p_val):
    targets = {name: 0 for name in SPLIT_NAMES}
    for positives in pos_dict.values():
        count = len(positives)
        if count <= 1:
            if np.random.uniform(0, 1) <= p_val:
                targets['train'] += count
            else:
                targets['test'] += count
        elif count == 2:
            targets['train'] += 1
            targets['test'] += 1
        else:
            train_count = int(count * ratio)
            validation_end = int(count * (ratio + 0.1))
            targets['train'] += train_count
            targets['validation'] += validation_end - train_count
            targets['test'] += count - validation_end
    return targets


def _specific_negative_groups(pos_dict, gene_set, tf_set, positive_keys):
    groups = {}
    original_negative_count = 0
    positive_sources = set(pos_dict)

    for source, positives in pos_dict.items():
        positive_targets = set(positives)
        for target in gene_set:
            target = int(target)
            if target == source or target in positive_targets:
                continue
            original_negative_count += 1
            edge = (int(source), target)
            key = pair_key(*edge)
            if key in positive_keys:
                continue
            group = groups.setdefault(key, [])
            if edge not in group:
                group.append(edge)

    missing_count = original_negative_count - sum(len(group) for group in groups.values())
    if missing_count == 0:
        return list(groups.values()), original_negative_count

    fallback_sources = [int(tf) for tf in tf_set if int(tf) not in positive_sources]
    tf_values = {int(tf) for tf in tf_set}
    fallback_targets = [int(gene) for gene in gene_set if int(gene) not in tf_values]
    for source in fallback_sources:
        for target in fallback_targets:
            edge = (source, target)
            key = pair_key(*edge)
            if key in positive_keys or key in groups:
                continue
            groups[key] = [edge]
            missing_count -= 1
            if missing_count == 0:
                return list(groups.values()), original_negative_count

    return list(groups.values()), original_negative_count


def _specific_negative_targets(pos_dict, gene_set, ratio):
    targets = {name: 0 for name in SPLIT_NAMES}
    for source, positives in pos_dict.items():
        positive_targets = set(positives)
        count = sum(
            int(target) != source and int(target) not in positive_targets
            for target in gene_set
        )
        train_count = int(count * ratio)
        validation_end = int(count * (ratio + 0.1))
        targets['train'] += train_count
        targets['validation'] += validation_end - train_count
        targets['test'] += count - validation_end
    return targets


def _scaled_isolated_targets(groups, reference_targets):
    total = sum(len(group) for group in groups)
    reference_total = sum(reference_targets.values())
    if total == reference_total:
        return reference_targets
    if total == 0:
        return {name: 0 for name in SPLIT_NAMES}

    raw_targets = {
        name: total * reference_targets[name] / reference_total
        for name in SPLIT_NAMES
    }
    targets = {name: int(raw_targets[name]) for name in SPLIT_NAMES}
    remaining = total - sum(targets.values())
    for name in sorted(
        SPLIT_NAMES,
        key=lambda split_name: raw_targets[split_name] - targets[split_name],
        reverse=True,
    )[:remaining]:
        targets[name] += 1

    singleton_count = sum(len(group) == 1 for group in groups)
    odd_splits = [name for name in SPLIT_NAMES if targets[name] % 2 == 1]
    while len(odd_splits) > singleton_count:
        receiver, donor = odd_splits[:2]
        targets[receiver] += 1
        targets[donor] -= 1
        odd_splits = [name for name in SPLIT_NAMES if targets[name] % 2 == 1]

    return targets


def Hard_Negative_Specific_train_test_val(label_file, Gene_file, TF_file, train_set_file,val_set_file,test_set_file,
                                          ratio=0.67, p_val=0.5):
    gene_set = pd.read_csv(Gene_file, index_col=0)['index'].values
    tf_set = pd.read_csv(TF_file, index_col=0)['index'].values
    label_values = pd.read_csv(label_file, index_col=0)[['TF', 'Target']].values

    pos_dict = {}
    for source, target in label_values:
        pos_dict.setdefault(int(source), []).append(int(target))

    positive_splits = _assign_edge_groups(
        _group_positive_edges(label_values),
        _specific_positive_targets(pos_dict, ratio, p_val),
    )
    positive_keys = {pair_key(source, target) for source, target in label_values}
    negative_groups, original_negative_count = _specific_negative_groups(
        pos_dict, gene_set, tf_set, positive_keys
    )
    original_negative_targets = _specific_negative_targets(pos_dict, gene_set, ratio)
    if sum(original_negative_targets.values()) != original_negative_count:
        raise ValueError('hard-negative targets do not match the original candidate count')
    negative_targets = _scaled_isolated_targets(
        negative_groups, original_negative_targets
    )
    negative_splits = _assign_edge_groups(negative_groups, negative_targets)

    _write_split(train_set_file, positive_splits['train'], negative_splits['train'])
    _write_split(val_set_file, positive_splits['validation'], negative_splits['validation'])
    _write_split(test_set_file, positive_splits['test'], negative_splits['test'])
