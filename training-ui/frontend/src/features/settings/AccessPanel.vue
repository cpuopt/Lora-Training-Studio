<script setup lang="ts">
import { ref } from 'vue'
import { ShieldCheck } from '@lucide/vue'
import { Alert, AlertDescription } from '@/components/ui/alert'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { api } from '@/services/api'

const error = ref('')

async function logout() {
  try {
    await api('/api/access/logout', { method: 'POST' })
    window.location.assign('/login')
  } catch (e: any) {
    error.value = e.message
  }
}
</script>

<template>
  <section class="flex max-w-3xl flex-col gap-4" aria-label="局域网访问">
    <Card class="gap-4 py-4">
      <CardHeader class="px-4">
        <div class="flex items-center gap-2">
          <ShieldCheck class="size-4 text-primary" />
          <CardTitle class="text-sm">局域网访问</CardTitle>
        </div>
        <CardDescription class="text-xs leading-relaxed">
          首次访问需设置密码，本地和远程统一登录。密码仅在本次服务进程内有效，登录不会自动过期；服务重启后重新设置。已登录用户均可管理环境、运行性能测试，并直接浏览服务进程可读取的图片与 TXT；无需目录授权，预览路径不限制在绑定目录内。
        </CardDescription>
      </CardHeader>

      <CardContent class="flex flex-col gap-3 px-4">
        <Alert v-if="error" variant="destructive">
          <AlertDescription>{{ error }}</AlertDescription>
        </Alert>
        <div class="flex items-center gap-2">
          <Button variant="destructive" size="sm" @click="logout">退出登录</Button>
        </div>
      </CardContent>
    </Card>
  </section>
</template>
