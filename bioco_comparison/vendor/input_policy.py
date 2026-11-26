"""Explicit public-GEO and authorized three-cohort input contracts."""
PUBLIC_REVISION='geo_public_v1'
ADNI_REVISION='adni_labels_20261102'
GEO_COHORTS=('GSE153712','GSE144858')
FULL_COHORTS=(*GEO_COHORTS,'ADNI')
LABEL_COUNTS={'GSE153712':{0:247,1:124},'GSE144858':{0:89,1:83},'ADNI':{0:204,1:52}}

def cohorts_for(manifest):
    if manifest.get('data_revision')==PUBLIC_REVISION and manifest.get('input_scope')=='geo_public':
        return GEO_COHORTS
    if manifest.get('diagnosis_revision')==ADNI_REVISION:
        return FULL_COHORTS
    raise ValueError('Expected geo_public_v1 or authorized adni_labels_20261102 input package')

def check_cohorts(frame,manifest):
    expected=cohorts_for(manifest)
    if set(frame.cohort)!=set(expected):raise ValueError('Input cohorts differ from declared scope')
    return expected
