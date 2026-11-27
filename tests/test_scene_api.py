import pytest

from uav_search.api_test import normalize_scene_response, parse_object_scores


@pytest.mark.parametrize('content', [
    'hut,rock;0.9,0.2',
    '{"objects":[{"name":"hut","score":0.9},{"name":"rock","score":0.2}]}',
    '[{"name":"hut","score":0.9},{"name":"rock","score":0.2}]',
    '```json\n{"objects":[{"name":"hut","score":0.9},{"name":"rock","score":0.2}]}\n```',
])
def test_structured_scene_output_preserves_valid_scores(content):
    assert parse_object_scores(normalize_scene_response(content)) == (['hut', 'rock'], [.9, .2])


@pytest.mark.parametrize('content', ['{"objects":[]}', '{"objects":[{"name":"hut","score":2}]}',
                                      '[{"box":[1,2,3,4]}]'])
def test_invalid_scene_output_cannot_create_semantic_evidence(content):
    with pytest.raises((ValueError, KeyError)):
        normalize_scene_response(content)
