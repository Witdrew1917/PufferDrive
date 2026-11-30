// Co-simulation hooks: an external simulator (nuPlan, see pufferlib/ocean/cosim/nuplan) owns the world and the ego.
//
// The scenario map holds the SDC (the only policy agent) plus static placeholder agents ("partner slots"). Every
// external tick the caller
//   1. pushes the external ego state into the SDC (c_cosim_set_ego) and the tracked objects into the partner slots
//      (c_cosim_set_partners),
//   2. publishes the observation of that state (c_cosim_publish_observations),
//   3. rolls the policy out with c_step; c_cosim_snapshot / c_cosim_restore bracket the part of the rollout that must
//      not persist (the caller snapshots after the first step, so goal and navigation bookkeeping advance one step
//      per external tick, as in training).
// All coordinates are in the scenario (map file) frame; world_mean is handled here.
#pragma once

static const char *c_cosim_enable(Drive *env) {
    if (env->sdc_track_index < 0)
        return "cosim: the scenario has no SDC";
    if (env->active_agent_count != 1 || env->active_agent_indices[0] != env->sdc_track_index)
        return "cosim: expected the SDC as the only policy agent (control_mode = control_sdc_only)";
    if (env->entities[env->sdc_track_index].controller != CONTROLLER_POLICY)
        return "cosim: the SDC must be policy controlled (sdc_controller = policy)";
    if (env->async_resets)
        return "cosim: async_resets must be off (the episode must never reset under the external simulator)";
    // The background agents become partner slots written by the external simulator. In SDC-only mode they were set
    // up as log replay; take them over (the expert list only feeds logging and rendering).
    for (int i = 0; i < env->static_agent_count; i++) {
        Entity *agent = &env->entities[env->static_agent_indices[i]];
        agent->controller = CONTROLLER_STATIC;
        agent->mark_as_expert = 0;
    }
    env->expert_static_agent_count = 0;

    int count = env->active_agent_count + env->static_agent_count;
    free(env->cosim_snapshot_entities);
    free(env->cosim_snapshot_indices);
    free(env->cosim_snapshot_logs);
    env->cosim_snapshot_entities = (Entity *)calloc(count, sizeof(Entity));
    env->cosim_snapshot_indices = (int *)calloc(count, sizeof(int));
    env->cosim_snapshot_logs = (Log *)calloc(env->active_agent_count, sizeof(Log));
    env->cosim_snapshot_count = count;
    for (int i = 0; i < env->active_agent_count; i++)
        env->cosim_snapshot_indices[i] = env->active_agent_indices[i];
    for (int i = 0; i < env->static_agent_count; i++)
        env->cosim_snapshot_indices[env->active_agent_count + i] = env->static_agent_indices[i];
    env->cosim_has_snapshot = 0;
    env->cosim_mode = 1;
    return NULL;
}

static int c_cosim_num_partner_slots(const Drive *env) { return env->static_agent_count; }

static void cosim_erase_partner(Entity *agent) {
    agent->x = agent->y = INVALID_POSITION;
    agent->vx = agent->vy = agent->vz = 0.0f;
}

// states: n rows of (x, y, heading, vx, vy, length, width); types: VEHICLE / PEDESTRIAN / CYCLIST.
static const char *c_cosim_set_partners(Drive *env, int n, const float *states, const int *types) {
    if (!env->cosim_mode)
        return "cosim: set_partners called before cosim_enable";
    if (n < 0 || n > env->static_agent_count)
        return "cosim: more partners than partner slots";
    for (int i = 0; i < n; i++) {
        const float *s = &states[i * 7];
        for (int k = 0; k < 7; k++) {
            if (!isfinite(s[k]))
                return "cosim: partner state is not finite";
        }
        if (!(s[5] > 0.0f) || !(s[6] > 0.0f))
            return "cosim: partner size must be positive";
        if (types[i] != VEHICLE && types[i] != PEDESTRIAN && types[i] != CYCLIST)
            return "cosim: partner type must be VEHICLE (1), PEDESTRIAN (2) or CYCLIST (3)";
    }
    for (int i = 0; i < n; i++) {
        const float *s = &states[i * 7];
        Entity *agent = &env->entities[env->static_agent_indices[i]];
        agent->type = types[i];
        agent->x = s[0] - env->world_mean_x;
        agent->y = s[1] - env->world_mean_y;
        agent->heading = normalize_heading(s[2]);
        agent->heading_x = cosf(agent->heading);
        agent->heading_y = sinf(agent->heading);
        agent->vx = s[3];
        agent->vy = s[4];
        agent->vz = 0.0f;
        agent->length = s[5];
        agent->width = s[6];
        agent->valid = 1;
        agent->removed = 0;
        agent->stopped = 0;
    }
    for (int i = n; i < env->static_agent_count; i++)
        cosim_erase_partner(&env->entities[env->static_agent_indices[i]]);
    return NULL;
}

// Overwrites the SDC's kinematic state with the external ego (the external controller, e.g. nuPlan's LQR tracker,
// does not follow the planned rollout exactly). vx, vy: world-frame velocity; yaw_rate (rad/s), a_long, a_lat
// (m/s^2) and steering_angle (rad, PufferDrive wheelbase) feed the dynamics model's internal state.
static const char *c_cosim_set_ego(Drive *env, float x, float y, float heading, float vx, float vy, float yaw_rate,
                                   float a_long, float a_lat, float steering_angle) {
    if (!env->cosim_mode)
        return "cosim: set_ego called before cosim_enable";
    float values[9] = {x, y, heading, vx, vy, yaw_rate, a_long, a_lat, steering_angle};
    for (int k = 0; k < 9; k++) {
        if (!isfinite(values[k]))
            return "cosim: ego state is not finite";
    }
    int agent_idx = env->sdc_track_index;
    Entity *agent = &env->entities[agent_idx];
    if (agent->removed)
        return "cosim: the ego was removed";
    agent->x = x - env->world_mean_x;
    agent->y = y - env->world_mean_y;
    agent->heading = normalize_heading(heading);
    agent->heading_x = cosf(agent->heading);
    agent->heading_y = sinf(agent->heading);
    agent->vx = vx;
    agent->vy = vy;
    agent->vz = 0.0f;
    agent->stopped = 0; // the external simulator owns the ego; GOAL_STOP re-stops it when the rollout reaches the goal
    float v_long = vx * agent->heading_x + vy * agent->heading_y;
    float v_lat = -vx * agent->heading_y + vy * agent->heading_x;
    if (env->dynamics_model == DELTA_LOCAL) {
        // The kinematic constraints read the previous step's displacement as the current motion.
        agent->prev_action_dx = v_long * env->dt;
        agent->prev_action_dy = v_lat * env->dt;
        agent->prev_action_dyaw = yaw_rate * env->dt;
    } else if (env->dynamics_model == JERK) {
        // Same bounds move_dynamics enforces.
        agent->a_long = clip(a_long, -5.0f, 2.5f);
        agent->a_lat = clip(a_lat, -4.0f, 4.0f);
        agent->steering_angle = clip(steering_angle, -0.55f, 0.55f);
    }
    if (navigation_loaded(env))
        update_navigation_state(env, agent_idx);
    return NULL;
}

// out: x, y, heading, vx, vy, a_long, a_lat, steering_angle of the SDC (scenario frame).
static void c_cosim_get_ego_state(const Drive *env, float *out) {
    const Entity *agent = &env->entities[env->sdc_track_index];
    out[0] = agent->x + env->world_mean_x;
    out[1] = agent->y + env->world_mean_y;
    out[2] = agent->heading;
    out[3] = agent->vx;
    out[4] = agent->vy;
    out[5] = agent->a_long;
    out[6] = agent->a_lat;
    out[7] = agent->steering_angle;
}

// Re-evaluates the ego's collision / offroad flags at the pushed state and writes the observations.
static const char *c_cosim_publish_observations(Drive *env) {
    if (!env->cosim_mode)
        return "cosim: publish_observations called before cosim_enable";
    int agent_idx = env->sdc_track_index;
    Entity *agent = &env->entities[agent_idx];
    agent->collision_state = 0;
    agent->offroad_state = 0;
    agent->rear_collision_state = 0;
    compute_agent_metrics(env, agent_idx);
    compute_observations(env);
    return NULL;
}

// Saves everything c_step mutates: the agents (by value; their trajectory arrays are never written by c_step),
// the timestep and the episode logs.
static const char *c_cosim_snapshot(Drive *env) {
    if (!env->cosim_mode)
        return "cosim: snapshot called before cosim_enable";
    for (int i = 0; i < env->cosim_snapshot_count; i++)
        env->cosim_snapshot_entities[i] = env->entities[env->cosim_snapshot_indices[i]];
    memcpy(env->cosim_snapshot_logs, env->logs, env->active_agent_count * sizeof(Log));
    env->cosim_snapshot_log = env->log;
    env->cosim_snapshot_timestep = env->timestep;
    env->cosim_has_snapshot = 1;
    return NULL;
}

static const char *c_cosim_restore(Drive *env) {
    if (!env->cosim_mode || !env->cosim_has_snapshot)
        return "cosim: restore called without a snapshot";
    for (int i = 0; i < env->cosim_snapshot_count; i++)
        env->entities[env->cosim_snapshot_indices[i]] = env->cosim_snapshot_entities[i];
    memcpy(env->logs, env->cosim_snapshot_logs, env->active_agent_count * sizeof(Log));
    env->log = env->cosim_snapshot_log;
    env->timestep = env->cosim_snapshot_timestep;
    return NULL;
}
