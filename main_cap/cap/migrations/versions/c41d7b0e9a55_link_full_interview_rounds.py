"""link the two rounds of a full interview

Revision ID: c41d7b0e9a55
Revises: a7c3e91f2b40
Create Date: 2026-12-01 12:20:00.000000

"""
from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision = 'c41d7b0e9a55'
down_revision = 'a7c3e91f2b40'
branch_labels = None
depends_on = None


def upgrade():
    with op.batch_alter_table('interview_sessions', schema=None) as batch_op:
        batch_op.add_column(sa.Column('linked_session_id', sa.Integer(), nullable=True))
        batch_op.create_index(batch_op.f('ix_interview_sessions_linked_session_id'), ['linked_session_id'],
                              unique=False)
        batch_op.create_foreign_key('fk_interview_sessions_linked_session_id', 'interview_sessions',
                                    ['linked_session_id'], ['id'], ondelete='SET NULL')


def downgrade():
    with op.batch_alter_table('interview_sessions', schema=None) as batch_op:
        batch_op.drop_constraint('fk_interview_sessions_linked_session_id', type_='foreignkey')
        batch_op.drop_index(batch_op.f('ix_interview_sessions_linked_session_id'))
        batch_op.drop_column('linked_session_id')
